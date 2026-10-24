"""K2：四类语义边表（本体用途子集）。

每类边一张 RECS `Relation` 表（总设计 §3.4）：

| 边 | 表名 | 语义 | 方向 |
|---|---|---|---|
| compose | `u_compose` | 概念构造（复合 → 成分） | 复合 → 成分 |
| isa | `u_isa` | 上位概念 / 类属（下位 → 上位） | 下位 → 上位 |
| has_property | `u_has_property` | 属性断言 | 主体 → 属性节点或值节点 |
| part_of | `u_part_of` | 部分-整体（部分 → 整体） | 部分 → 整体 |

`compose`（概念怎么造出来）与 `part_of`（实体在结构上属于谁）必须分开，
本模块领域中立：不出现任何剧情词。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from EntelechySystem.Tools.recs_loader import load_recs_classes

# 四类边的边名（内核 API 用边名，落表为 `u_` 前缀表名）。
EDGE_KINDS: tuple[str, ...] = ("compose", "isa", "has_property", "part_of")

# 边名 → RECS Relation 表名。
EDGE_TABLE_NAMES: dict[str, str] = {
    "compose": "u_compose",
    "isa": "u_isa",
    "has_property": "u_has_property",
    "part_of": "u_part_of",
}

# 公共属性列（总设计 §3.4）：V0 只要求 `source` 可用，其余可空。
EDGE_ATTR_DTYPES: dict[str, np.dtype | type] = {
    "confidence": np.float32,   # 置信度；0.0 表示未设定
    "source": np.dtype("U32"),  # 人写 / 标注 / 导入 / 派生
    "valid_from": np.int64,     # 有效期起点；0 表示未设定
    "valid_to": np.int64,       # 有效期终点；0 表示未设定
}

# 按边类的自定义属性列（RECS Relation 允许任意属性列；总设计 §3.4，2026-10-24 T3 定稿）：
# - u_has_property.`value`：属性断言的值（字符串存边列，不建值节点旁路表）。
# - u_compose.`role`：事件实例成分的角色（actor/object/target），用边列区分，不新建边类。
EDGE_CUSTOM_ATTR_DTYPES: dict[str, dict[str, np.dtype]] = {
    "has_property": {"value": np.dtype("U32")},
    "compose": {"role": np.dtype("U16")},
}


def _edge_dtypes(kind: str) -> dict[str, np.dtype | type]:
    """合并公共列与该边类自定义列，得到建表 dtype 映射。

    Args:
        kind: 边名。

    Returns:
        dict[str, np.dtype | type]: 列名到 dtype 的映射。
    """
    merged = dict(EDGE_ATTR_DTYPES)
    merged.update(EDGE_CUSTOM_ATTR_DTYPES.get(kind, {}))
    return merged

_, _Relation = load_recs_classes()


def _check_kind(kind: str) -> None:
    """校验边名是否属于四类边。

    Args:
        kind: 边名。

    Raises:
        ValueError: 当边名非法时抛出。
    """
    if kind not in EDGE_KINDS:
        raise ValueError(f"非法边名：{kind!r}；允许取值为 {list(EDGE_KINDS)}。")


class UEdgeStore:
    """四类语义边表：批量连接、断开与查询的封装。

    Args:
        capacity: 每张边表的初始容量。

    Examples:
        >>> edges = UEdgeStore(capacity=8)
        >>> _ = edges.add_edges("compose", [10, 10], [11, 12], source="人写")
        >>> sorted(edges.targets("compose", 10).tolist())
        [11, 12]
    """

    def __init__(self, capacity: int = 1024) -> None:
        self._relations: dict[str, object] = {
            kind: _Relation(
                name=EDGE_TABLE_NAMES[kind],
                capacity=int(capacity),
                attr_dtypes=_edge_dtypes(kind),
            )
            for kind in EDGE_KINDS
        }
        # (src_uid, dst_uid) -> 边行索引，用于去重与批量断开。
        self._edge_index: dict[str, dict[tuple[int, int], int]] = {kind: {} for kind in EDGE_KINDS}

    # ------------------------------- 只读访问 -------------------------------
    def relation(self, kind: str):
        """返回某类边底层的 RECS Relation 对象（供读接口投影）。

        Args:
            kind: 边名。

        Returns:
            RECS Relation 实例。
        """
        _check_kind(kind)
        return self._relations[kind]

    def edge_count(self, kind: str) -> int:
        """返回某类边的数量。

        Args:
            kind: 边名。

        Returns:
            int: 边数。
        """
        return int(self.relation(kind).size)

    def _pairs(self, kind: str) -> tuple[np.ndarray, np.ndarray]:
        """返回某类边当前的 (src_uid, dst_uid) 切片。

        Args:
            kind: 边名。

        Returns:
            tuple[np.ndarray, np.ndarray]: 两端 uid 数组。
        """
        rel = self.relation(kind)
        size = int(rel.size)
        return (
            np.asarray(rel.d["src_uid"][:size], dtype=np.int64),
            np.asarray(rel.d["dst_uid"][:size], dtype=np.int64),
        )

    def _rebuild_edge_index(self, kind: str) -> None:
        """重建某类边的 (src, dst) 索引。

        Args:
            kind: 边名。
        """
        src, dst = self._pairs(kind)
        self._edge_index[kind] = {(int(s), int(d)): i for i, (s, d) in enumerate(zip(src, dst))}

    # ------------------------------- 批量写入 -------------------------------
    def add_edges(
        self,
        kind: str,
        src_uids,
        dst_uids,
        *,
        source: str = "人写",
        confidence=None,
        valid_from=None,
        valid_to=None,
        **attrs,
    ) -> np.ndarray:
        """批量添加边；已存在的 (src, dst) 对自动跳过（幂等）。

        Args:
            kind: 边名（compose / isa / has_property / part_of）。
            src_uids: 源 uid 序列。
            dst_uids: 目标 uid 序列（与源等长）。
            source: 来源；标量或序列。
            confidence: 置信度；标量或序列，默认 0.0（未设定）。
            valid_from: 有效期起点；标量或序列，默认 0。
            valid_to: 有效期终点；标量或序列，默认 0。
            **attrs: 该边类的自定义列（如 has_property 的 `value`、compose 的 `role`），
                标量或与源等长的序列。

        Returns:
            np.ndarray: 本次新增边在表内的行索引（int64）。

        Raises:
            ValueError: 当边名非法、两端长度不一致或自定义列非法时抛出。
        """
        _check_kind(kind)
        src = np.asarray(src_uids, dtype=np.int64).reshape(-1)
        dst = np.asarray(dst_uids, dtype=np.int64).reshape(-1)
        if src.shape[0] != dst.shape[0]:
            raise ValueError("批量加边要求源和目标长度一致。")
        if src.size == 0:
            return np.empty(0, dtype=np.int64)

        index = self._edge_index[kind]
        keep = np.array(
            [(int(s), int(d)) not in index for s, d in zip(src, dst)],
            dtype=bool,
        )
        if not keep.any():
            return np.empty(0, dtype=np.int64)
        src_new = src[keep]
        dst_new = dst[keep]
        n = src_new.shape[0]

        dtypes = _edge_dtypes(kind)
        unknown = [name for name in attrs if name not in dtypes]
        if unknown:
            raise ValueError(f"边类 {kind} 不存在自定义列 {unknown}；可用列：{sorted(dtypes)}。")
        attrs = {**attrs}
        attrs["source"] = self._column_values(source, dtypes["source"], n, "人写")
        attrs["confidence"] = self._column_values(confidence, dtypes["confidence"], n, 0.0)
        attrs["valid_from"] = self._column_values(valid_from, dtypes["valid_from"], n, 0)
        attrs["valid_to"] = self._column_values(valid_to, dtypes["valid_to"], n, 0)
        for column in dtypes:
            if column not in attrs:
                attrs[column] = np.full(n, "" if dtypes[column].kind == "U" else 0, dtype=dtypes[column])
        added = np.asarray(self.relation(kind).add(src_new, dst_new, **attrs), dtype=np.int64)
        for offset, row in enumerate(added):
            index[(int(src_new[offset]), int(dst_new[offset]))] = int(row)
        return added

    @staticmethod
    def _column_values(values, dtype, n: int, default):
        """把标量或序列规范化为边属性列。

        Args:
            values: 标量、序列或 None。
            dtype: 目标列 dtype。
            n: 目标长度。
            default: values 为 None 时的填充值。

        Returns:
            np.ndarray: 长度 `n` 的列数据。

        Raises:
            ValueError: 当序列长度不一致时抛出。
        """
        if values is None:
            return np.full(n, default, dtype=dtype)
        if np.isscalar(values) and not isinstance(values, (list, tuple, np.ndarray)):
            return np.full(n, values, dtype=dtype)
        arr = np.asarray(values, dtype=dtype)
        if arr.shape[0] != n:
            raise ValueError(f"边属性列长度不一致：期望 {n}，实际 {arr.shape[0]}。")
        return arr

    def remove_edges(self, kind: str, src_uids, dst_uids) -> int:
        """批量断开 (src, dst) 配对边；不存在的配对静默忽略。

        Args:
            kind: 边名。
            src_uids: 源 uid 序列。
            dst_uids: 目标 uid 序列（与源等长）。

        Returns:
            int: 实际删除的边数。

        Raises:
            ValueError: 当两端长度不一致时抛出。
        """
        _check_kind(kind)
        src = np.asarray(src_uids, dtype=np.int64).reshape(-1)
        dst = np.asarray(dst_uids, dtype=np.int64).reshape(-1)
        if src.shape[0] != dst.shape[0]:
            raise ValueError("批量断开边要求源和目标长度一致。")

        rel = self.relation(kind)
        size = int(rel.size)
        if size == 0:
            return 0

        remove_keys = {(int(s), int(d)) for s, d in zip(src, dst)}
        cur_src, cur_dst = self._pairs(kind)
        remove_mask = np.fromiter(
            ((int(s), int(d)) in remove_keys for s, d in zip(cur_src, cur_dst)),
            dtype=bool,
            count=size,
        )
        removed = int(np.count_nonzero(remove_mask))
        if removed == 0:
            return 0

        rel.remove_by_indices(np.nonzero(remove_mask)[0])
        self._rebuild_edge_index(kind)
        return removed

    # ------------------------------- 批量查询 -------------------------------
    def has_edge(self, kind: str, src_uid: int, dst_uid: int) -> bool:
        """判断单条边是否存在。

        Args:
            kind: 边名。
            src_uid: 源 uid。
            dst_uid: 目标 uid。

        Returns:
            bool: 存在返回 True。
        """
        return (int(src_uid), int(dst_uid)) in self._edge_index[kind]

    def targets(self, kind: str, src_uid: int) -> np.ndarray:
        """按源 uid 查询全部目标 uid（批量）。

        Args:
            kind: 边名。
            src_uid: 源 uid。

        Returns:
            np.ndarray: 目标 uid 数组。
        """
        rel = self.relation(kind)
        idxs = rel.query(src_uid=int(src_uid), return_="indices")
        if idxs.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.asarray(rel.d["dst_uid"][idxs], dtype=np.int64)

    def sources(self, kind: str, dst_uid: int) -> np.ndarray:
        """按目标 uid 查询全部源 uid（批量）。

        Args:
            kind: 边名。
            dst_uid: 目标 uid。

        Returns:
            np.ndarray: 源 uid 数组。
        """
        rel = self.relation(kind)
        idxs = rel.query(dst_uid=int(dst_uid), return_="indices")
        if idxs.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.asarray(rel.d["src_uid"][idxs], dtype=np.int64)

    def edges(self, kind: str) -> list[tuple[int, int]]:
        """列出某类边的全部 (src, dst) 对。

        Args:
            kind: 边名。

        Returns:
            list[tuple[int, int]]: 边对列表（按表内顺序）。
        """
        src, dst = self._pairs(kind)
        return [(int(s), int(d)) for s, d in zip(src, dst)]

    def compose_closure(self, root_uid: int) -> np.ndarray:
        """按 compose 边逐层展开复合节点的成分闭包（BFS，含根节点）。

        用于验证递归组合与子单元复用（T1 微案例）：
        `U(猫头鹰) -> {猫头, 鹰}`，`U(猫头) -> {猫, 头}`，闭包应含全部后代。

        Args:
            root_uid: 复合节点 uid。

        Returns:
            np.ndarray: 闭包内全部 uid（含根，去重，BFS 序）。
        """
        visited = {int(root_uid)}
        frontier = np.asarray([int(root_uid)], dtype=np.int64)
        order: list[int] = [int(root_uid)]
        while frontier.size:
            nxt = np.unique(
                np.concatenate([self.targets("compose", int(uid)) for uid in frontier])
                if frontier.size
                else np.empty(0, dtype=np.int64)
            )
            frontier = np.asarray([int(uid) for uid in nxt if int(uid) not in visited], dtype=np.int64)
            for uid in frontier:
                visited.add(int(uid))
                order.append(int(uid))
        return np.asarray(order, dtype=np.int64)

    def parents_of(self, kind: str, uid: int) -> np.ndarray:
        """查询某节点在指定边上的全部父端（compose/part_of/isa 的反向可达）。

        Args:
            kind: 边名。
            uid: 子端（dst）uid。

        Returns:
            np.ndarray: 源端 uid 数组。
        """
        return self.sources(kind, uid)
