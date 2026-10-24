"""K1：U 节点列存池（本体用途子集）。

把 U 节点统一落到 RECS 实体池（默认 NumPy 后端），任意层级共用同一 schema
（对应总设计 §3.3：所有层级 U 的数据结构完全一致）。

本模块领域中立：不出现任何剧情词；节点的具体语义（`u_type`、`measure` 等）
由 TBox 数据声明，不由内核硬编码（总设计 §3.1「机制与数据分离」）。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from EntelechySystem.Tools.recs_loader import load_recs_classes

# u_type 允许值（总设计 K1 列定义，2026-10-24 T3 补充概念实例/事件类/事件实例层位）；
# 内核只保存字符串，不做剧情相关枚举。
U_TYPES: tuple[str, ...] = (
    "基元",
    "汉字",
    "词",
    "短语",
    "概念类",
    "概念实例",
    "事件类",
    "事件实例",
    "属性概念",
)

# K1 列 schema（`i`/`o` 由 RECS 管理，不在此声明）。
# 约束：不预置 V0 用不到的多列；新增列必须由真实数据驱动，先改总设计再改代码。
NODE_ATTR_DTYPES: dict[str, np.dtype | type] = {
    "name": np.dtype("U64"),        # 规范化名称
    "u_type": np.dtype("U32"),      # 层级类型（见 U_TYPES）
    "level": np.int8,               # 层级（基元从 0 起）
    "pos": np.dtype("U16"),         # 词性；非语言概念可空（空串）
    "measure": np.float32,          # 测度；V0 只留一列，语义由 TBox 声明
    "cache_enable": bool,           # 固化记忆标记
    "source": np.dtype("U32"),      # 人写 / 标注 / 导入
    "valid_from": np.int64,         # 有效期起点；0 表示未设定
    "valid_to": np.int64,           # 有效期终点；0 表示未设定
}

_RECS, _ = load_recs_classes()


def _as_string_column(values, dtype: np.dtype, n: int, default: str) -> np.ndarray:
    """把标量或序列规范化为字符串列数组。

    Args:
        values: 标量字符串、字符串序列或 None。
        dtype: 目标 NumPy 字符串 dtype。
        n: 目标长度。
        default: values 为 None 时的填充值。

    Returns:
        np.ndarray: 长度 `n` 的字符串数组。

    Raises:
        ValueError: 当序列长度与节点数不一致时抛出。
    """
    if values is None:
        return np.full(n, default, dtype=dtype)
    if isinstance(values, str):
        return np.full(n, values, dtype=dtype)
    arr = np.asarray(values, dtype=dtype)
    if arr.shape[0] != n:
        raise ValueError(f"字符串列长度不一致：期望 {n}，实际 {arr.shape[0]}。")
    return arr


def _as_number_column(values, dtype, n: int, default) -> np.ndarray:
    """把标量或序列规范化为数值/布尔列数组。

    Args:
        values: 标量、序列或 None。
        dtype: 目标 dtype。
        n: 目标长度。
        default: values 为 None 时的填充值。

    Returns:
        np.ndarray: 长度 `n` 的数组。

    Raises:
        ValueError: 当序列长度与节点数不一致时抛出。
    """
    if values is None:
        return np.full(n, default, dtype=dtype)
    if np.isscalar(values):
        return np.full(n, values, dtype=dtype)
    arr = np.asarray(values, dtype=dtype)
    if arr.shape[0] != n:
        raise ValueError(f"数值列长度不一致：期望 {n}，实际 {arr.shape[0]}。")
    return arr


class UNodePool:
    """U 节点列存池：K1 schema 的批量写入与查询封装。

    Args:
        capacity: 初始容量（实体行数）。
        backend: RECS 后端名；V0 固定 NumPy 语义，透传给 RECS。

    Examples:
        >>> pool = UNodePool()
        >>> uids = pool.add_nodes(["猫", "头"], ["词", "词"], [1, 1])
        >>> pool.uid_by_name("猫") == int(uids[0])
        True
    """

    def __init__(self, capacity: int = 1024, backend: str = "numpy") -> None:
        self._pool = _RECS(capacity=int(capacity), attr_dtypes=dict(NODE_ATTR_DTYPES), backend=backend)

    # ------------------------------- 只读访问 -------------------------------
    @property
    def pool(self):
        """返回底层 RECS 实体池对象（供读接口投影，不建议业务侧直接写列）。"""
        return self._pool

    @property
    def node_count(self) -> int:
        """返回已分配节点数（含被禁用的行）。"""
        return int(self._pool.size)

    def _column(self, name: str) -> np.ndarray:
        """返回某列的当前有效切片（NumPy）。

        Args:
            name: 列名。

        Returns:
            np.ndarray: 长度为 `node_count` 的列数据。
        """
        arr = self._pool.d[name]
        if isinstance(arr, np.ndarray):
            return arr[: self.node_count]
        return self._pool.backend.to_numpy(arr[: self.node_count])

    # ------------------------------- 批量写入 -------------------------------
    def add_nodes(
        self,
        names,
        u_types,
        levels,
        *,
        pos=None,
        measure=None,
        cache_enable=None,
        source: str = "人写",
        valid_from=None,
        valid_to=None,
    ) -> np.ndarray:
        """批量添加 U 节点，返回新节点的 uid 数组。

        Args:
            names: 名称序列（必填，长度 n）。
            u_types: `u_type` 序列（必填，长度 n；取值见 `U_TYPES`）。
            levels: 层级序列（必填，长度 n）。
            pos: 词性；标量或序列，默认空串。
            measure: 测度；标量或序列，默认 0.0。
            cache_enable: 固化记忆标记；标量或序列，默认 False。
            source: 来源；标量或序列，默认「人写」。
            valid_from: 有效期起点；标量或序列，默认 0（未设定）。
            valid_to: 有效期终点；标量或序列，默认 0（未设定）。

        Returns:
            np.ndarray: 新节点 uid（int64，长度 n）。

        Raises:
            ValueError: 当任一必填序列长度不一致，或 `u_type` 取值不在 `U_TYPES` 时抛出。

        Examples:
            >>> pool = UNodePool(capacity=8)
            >>> uids = pool.add_nodes(["猫头"], ["短语"], [2])
            >>> len(uids)
            1
        """
        name_arr = np.asarray(names, dtype=NODE_ATTR_DTYPES["name"])
        n = name_arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.int64)

        u_type_arr = _as_string_column(u_types, NODE_ATTR_DTYPES["u_type"], n, "")
        bad = [t for t in np.unique(u_type_arr) if t not in U_TYPES]
        if bad:
            raise ValueError(f"非法 u_type：{bad}；允许取值为 {list(U_TYPES)}。")

        level_arr = _as_number_column(levels, NODE_ATTR_DTYPES["level"], n, 0)
        columns = {
            "name": name_arr,
            "u_type": u_type_arr,
            "level": level_arr,
            "pos": _as_string_column(pos, NODE_ATTR_DTYPES["pos"], n, ""),
            "measure": _as_number_column(measure, NODE_ATTR_DTYPES["measure"], n, 0.0),
            "cache_enable": _as_number_column(cache_enable, bool, n, False),
            "source": _as_string_column(source, NODE_ATTR_DTYPES["source"], n, "人写"),
            "valid_from": _as_number_column(valid_from, NODE_ATTR_DTYPES["valid_from"], n, 0),
            "valid_to": _as_number_column(valid_to, NODE_ATTR_DTYPES["valid_to"], n, 0),
        }

        idxs = self._pool.add(n, **columns)
        idxs = np.asarray(idxs, dtype=np.int64)
        return self._column("i")[idxs].astype(np.int64)

    def disable_nodes(self, uids) -> np.ndarray:
        """按 uid 批量禁用节点（RECS 语义 remove = disable，行数不变）。

        Args:
            uids: 单个 uid 或 uid 序列。

        Returns:
            np.ndarray: 实际被禁用的行索引。
        """
        uid_arr = np.atleast_1d(np.asarray(uids, dtype=np.int64))
        i_col = self._column("i")
        local_mask = np.isin(i_col, uid_arr)
        local_idxs = np.nonzero(local_mask)[0]
        if local_idxs.size:
            self._pool.disable(local_idxs)
        return local_idxs

    # ------------------------------- 批量查询 -------------------------------
    def uid_by_name(self, name: str) -> Optional[int]:
        """按名称精确查找节点 uid（字符串列比较遵循 RECS 规范，用 NumPy 逐元素比较）。

        Args:
            name: 节点规范化名称。

        Returns:
            Optional[int]: 命中首个匹配 uid；未命中返回 None。
        """
        matches = np.nonzero(self._column("name") == np.asarray(name, dtype=NODE_ATTR_DTYPES["name"]))[0]
        if matches.size == 0:
            return None
        return int(self._column("i")[matches[0]])

    def uids_by_names(self, names) -> np.ndarray:
        """按名称集合批量查找 uid（保持节点插入顺序）。

        Args:
            names: 名称序列。

        Returns:
            np.ndarray: 命中的 uid 数组（int64）。
        """
        name_arr = np.asarray(names, dtype=NODE_ATTR_DTYPES["name"])
        mask = np.isin(self._column("name"), name_arr)
        return self._column("i")[mask].astype(np.int64)

    def uids_by_u_type(self, u_type: str) -> np.ndarray:
        """按 `u_type` 查找 uid（默认仅返回激活节点）。

        Args:
            u_type: 层级类型取值。

        Returns:
            np.ndarray: 命中且激活的 uid 数组。
        """
        type_mask = self._column("u_type") == np.asarray(u_type, dtype=NODE_ATTR_DTYPES["u_type"])
        active = np.asarray(self._pool.active_mask, dtype=bool)[: self.node_count]
        return self._column("i")[type_mask & active].astype(np.int64)

    def records(self, uids=None) -> dict[str, np.ndarray]:
        """按 uid 读出节点行记录；uids 为 None 时返回全部激活节点。

        Args:
            uids: 单个 uid 或 uid 序列；None 表示全部激活节点。

        Returns:
            dict[str, np.ndarray]: 列名到数据的映射（含 `i`、`o`）。
        """
        i_col = self._column("i")
        active_all = np.asarray(self._pool.active_mask, dtype=bool)[: self.node_count]
        if uids is None:
            local_idxs = np.nonzero(active_all)[0]
        else:
            uid_arr = np.atleast_1d(np.asarray(uids, dtype=np.int64))
            local_idxs = np.nonzero(np.isin(i_col, uid_arr))[0]

        result: dict[str, np.ndarray] = {}
        for col in NODE_ATTR_DTYPES:
            result[col] = self._column(col)[local_idxs]
        result["i"] = i_col[local_idxs]
        result["o"] = active_all[local_idxs]
        return result
