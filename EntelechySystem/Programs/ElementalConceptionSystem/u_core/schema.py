"""D1/D2 数据契约的加载与校验（T3 · M2 对 SS 的契约交付物）。

把 TBox / ABox YAML 文件映射进 U 核（K1 节点 + K2 边），映射约定以总设计
§3.6「D1/D2 → U 核的映射约定」为唯一定义，本模块只是其实现：

- 类必须映射为 `u_type=概念类` 的 U 节点，`isa` / `has_property` 走 K2 边，
  **不得旁路建表**（总设计 §3.6 / F1）。
- `schema_version` 必填；加载器拒绝不认识的版本并给出明确报错（D3）。
- 升级原则：迁移引擎，不迁移数据；本模块不认识当前版本之外的文件。

消费方（SS）只应通过本模块与后续 K3 读接口拿数据，不直接触 RECS 表（F6）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from EntelechySystem.Programs.ElementalConceptionSystem.u_core.edges import UEdgeStore
from EntelechySystem.Programs.ElementalConceptionSystem.u_core.pool import UNodePool

# 加载器支持的 schema 版本（D3：确需改 schema 时写迁移脚本并升版本，不做双写）。
SUPPORTED_SCHEMA_VERSION = 1


class SchemaValidationError(ValueError):
    """TBox / ABox 数据不符合 D1/D2 契约时抛出，报错信息必须可定位。"""


@dataclass(frozen=True)
class Axiom:
    """一条霍恩子句公理（规则文本由 T2 解释器消费，本模块只原样携带）。

    Args:
        id: 公理编号（TBox 内唯一）。
        horn: 霍恩子句文本。
    """

    id: str
    horn: str


@dataclass
class TBox:
    """D1 TBox 的解析结果。

    Attributes:
        tbox_id: 本体标识。
        classes: 类名 → 上位类名列表。
        properties: 属性名 → 取值范围列表（列表次序即 `le` 的可比次序）。
        event_types: 受控事件词表。
        axioms: 公理列表。
    """

    tbox_id: str
    classes: dict[str, list[str]] = field(default_factory=dict)
    properties: dict[str, list[str]] = field(default_factory=dict)
    event_types: list[str] = field(default_factory=list)
    axioms: list[Axiom] = field(default_factory=list)


@dataclass
class LoadedKnowledgeBase:
    """TBox + ABox 装载后的 U 核实例（M2 契约交付物的运行时形态）。

    Attributes:
        tbox: TBox 解析结果。
        nodes: K1 节点池。
        edges: K2 边表组。
        uid_of: 名称 → uid 映射（加载期构建，查询用）。
    """

    tbox: TBox
    nodes: UNodePool
    edges: UEdgeStore
    uid_of: dict[str, int] = field(default_factory=dict)

    def uid(self, name: str) -> int:
        """按名称取 uid。

        Args:
            name: 节点名称。

        Returns:
            int: uid。

        Raises:
            KeyError: 名称不存在时抛出。
        """
        if name not in self.uid_of:
            raise KeyError(f"U 核中不存在节点：{name!r}")
        return int(self.uid_of[name])

    def project_facts(self) -> set[tuple[str, ...]]:
        """把 K1/K2 投影为谓词事实集合（K3 `holds/query` 的底层视图，也供 SS 自证）。

        事实谓词形式（字符串元组）：
        - ("isa", 下位名, 上位名)
        - ("has_property", 主体名, 属性名, 值)
        - ("compose", 复合名, 成分名, role)
        - ("part_of", 部分名, 整体名)
        - ("event", 事件名) —— 事件实例存在性；参与者经 compose+role 查询

        Returns:
            set[tuple[str, ...]]: 事实集合。
        """
        name_by_uid = {uid: name for name, uid in self.uid_of.items()}
        facts: set[tuple[str, ...]] = set()
        for kind in ("isa", "part_of", "compose"):
            for src, dst in self.edges.edges(kind):
                src_name, dst_name = name_by_uid[src], name_by_uid[dst]
                if kind == "compose":
                    rel = self.edges.relation("compose")
                    idx = int(rel.query(src_uid=src, dst_uid=dst, return_="indices")[0])
                    role = str(rel.d["role"][idx])
                    facts.add(("compose", src_name, dst_name, role))
                else:
                    facts.add((kind, src_name, dst_name))
        rel = self.edges.relation("has_property")
        size = int(rel.size)
        src_arr = rel.d["src_uid"][:size]
        dst_arr = rel.d["dst_uid"][:size]
        val_arr = rel.d["value"][:size]
        for s, d, v in zip(src_arr, dst_arr, val_arr):
            facts.add(("has_property", name_by_uid[int(s)], name_by_uid[int(d)], str(v)))
        return facts


def read_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML 文件并校验顶层为映射。

    Args:
        path: 文件绝对路径。

    Returns:
        dict[str, Any]: 顶层映射。

    Raises:
        SchemaValidationError: 顶层不是映射时抛出。
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SchemaValidationError(f"{path}：顶层必须是映射（mapping），实际为 {type(data).__name__}。")
    return data


def _check_version(data: dict[str, Any], path: str | Path) -> None:
    """校验 `schema_version` 必填且为已知版本（D3）。

    Args:
        data: 文件顶层映射。
        path: 文件路径（用于报错定位）。

    Raises:
        SchemaValidationError: 版本缺失或未知时抛出。
    """
    if "schema_version" not in data:
        raise SchemaValidationError(f"{path}：缺少必填字段 schema_version。")
    version = data["schema_version"]
    if version != SUPPORTED_SCHEMA_VERSION:
        raise SchemaValidationError(
            f"{path}：schema_version={version!r} 不被支持；当前加载器只认识 v{SUPPORTED_SCHEMA_VERSION}。"
            "升级原则是迁移引擎不迁移数据，请先写迁移脚本。"
        )


def load_tbox(path: str | Path) -> TBox:
    """加载并校验 D1 TBox。

    Args:
        path: tbox.yaml 路径。

    Returns:
        TBox: 解析结果。

    Raises:
        SchemaValidationError: 版本非法、结构缺失或字段重复时抛出。
    """
    data = read_yaml(path)
    _check_version(data, path)
    for key in ("tbox_id", "classes", "properties"):
        if key not in data:
            raise SchemaValidationError(f"{path}：TBox 缺少必填段 {key}。")

    classes: dict[str, list[str]] = {}
    for entry in data["classes"]:
        cid = str(entry["id"])
        if cid in classes:
            raise SchemaValidationError(f"{path}：类重复声明 {cid}。")
        classes[cid] = [str(p) for p in entry.get("isa", [])]

    properties: dict[str, list[str]] = {}
    for entry in data["properties"]:
        pid = str(entry["id"])
        if pid in properties:
            raise SchemaValidationError(f"{path}：属性重复声明 {pid}。")
        properties[pid] = [str(v) for v in entry.get("range", [])]

    event_types = [str(entry["id"]) for entry in data.get("event_types", [])]

    axioms: list[Axiom] = []
    axiom_ids: set[str] = set()
    for entry in data.get("axioms", []):
        aid = str(entry["id"])
        if aid in axiom_ids:
            raise SchemaValidationError(f"{path}：公理重复声明 {aid}。")
        axiom_ids.add(aid)
        axioms.append(Axiom(id=aid, horn=str(entry["horn"])))

    return TBox(
        tbox_id=str(data["tbox_id"]),
        classes=classes,
        properties=properties,
        event_types=event_types,
        axioms=axioms,
    )


def validate_abox(data: dict[str, Any], tbox: TBox, path: str | Path) -> None:
    """按 D1 受控词表校验 D2 ABox（不落库先校验，报错可定位）。

    Args:
        data: abox.yaml 顶层映射。
        tbox: 已加载的 TBox。
        path: 文件路径（用于报错定位）。

    Raises:
        SchemaValidationError: 版本非法，或类/属性/事件类型/边类型越出受控词表时抛出。
    """
    _check_version(data, path)
    entity_ids: set[str] = set()
    for entry in data.get("entities", []):
        eid = str(entry["id"])
        if eid in entity_ids:
            raise SchemaValidationError(f"{path}：实体重复声明 {eid}。")
        entity_ids.add(eid)
        cls = str(entry["class"])
        if cls not in tbox.classes:
            raise SchemaValidationError(f"{path}：实体 {eid} 的类 {cls} 未在 TBox classes 声明。")
        for prop in entry.get("facts", {}):
            if prop not in tbox.properties:
                raise SchemaValidationError(f"{path}：实体 {eid} 的属性 {prop} 未在 TBox properties 声明。")

    event_type_set = set(tbox.event_types)
    if data.get("events") and not event_type_set:
        raise SchemaValidationError(f"{path}：ABox 含 events，但 TBox 未声明 event_types 受控词表。")
    for entry in data.get("events", []):
        etype = str(entry["type"])
        if etype not in event_type_set:
            raise SchemaValidationError(f"{path}：事件类型 {etype} 未在 TBox event_types 声明。")
        if "t" not in entry:
            raise SchemaValidationError(f"{path}：事件 {etype} 缺少时序字段 t（C3：V0 只要事件时序子图）。")
        for role in ("actor", "object", "target"):
            if role in entry and str(entry[role]) not in entity_ids:
                raise SchemaValidationError(f"{path}：事件 {entry.get('t')}/{etype} 的 {role}={entry[role]} 不是已声明实体。")

    for entry in data.get("relations", []):
        etype = str(entry["type"])
        if etype not in ("isa", "has_property", "compose", "part_of"):
            raise SchemaValidationError(f"{path}：relation 类型 {etype} 不属于 K2 四类边。")
        for side in ("src", "dst"):
            if side not in entry or not str(entry[side]):
                raise SchemaValidationError(f"{path}：relation {entry} 缺少 {side}。")
            # 端点允许是未声明实体（如 part_of 的整体背景节点）：装载时派生补建，见映射约定。


def _fact_value(value: Any) -> str:
    """把 ABox 事实值规范化为边 `value` 列字符串。

    布尔值映射为 `true` / `false`，与 TBox range 的受控词表写法一致；
    其余值转字符串原样存储。

    Args:
        value: YAML 解析出的事实值。

    Returns:
        str: 规范化字符串。
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_u_core(tbox: TBox, abox: dict[str, Any], *, capacity: int = 1024) -> LoadedKnowledgeBase:
    """按映射约定把 TBox / ABox 装进 U 核（K1 节点 + K2 边，无旁路表）。

    Args:
        tbox: 已加载的 TBox。
        abox: 已校验的 ABox 顶层映射。
        capacity: U 核各表初始容量。

    Returns:
        LoadedKnowledgeBase: 含节点池、边表与名称映射。

    Raises:
        SchemaValidationError: 名称冲突（同名不同层）时抛出。
    """
    nodes = UNodePool(capacity=capacity)
    edges = UEdgeStore(capacity=capacity)
    uid_of: dict[str, int] = {}

    def _ensure(name: str, u_type: str, level: int, source: str) -> int:
        """确保节点存在并返回 uid（同名幂等复用；类型冲突报错）。

        Args:
            name: 规范化名称。
            u_type: 层级类型。
            level: 层级。
            source: 来源标记。

        Returns:
            int: uid。

        Raises:
            SchemaValidationError: 同名节点类型不一致时抛出。
        """
        if name in uid_of:
            existing = nodes.records(uid_of[name])["u_type"][0]
            if str(existing) != u_type:
                raise SchemaValidationError(f"名称冲突：{name!r} 已存在为 {existing!r}，不能建为 {u_type!r}。")
            return uid_of[name]
        uid_of[name] = int(nodes.add_nodes([name], [u_type], [level], source=source)[0])
        return uid_of[name]

    # TBox：类（含隐式上位）/ 属性 / 事件类 → 节点；isa 落边。
    for cid in tbox.classes:
        _ensure(cid, "概念类", 1, "人写")
    for cid, supers in tbox.classes.items():
        for super_name in supers:
            _ensure(super_name, "概念类", 1, "派生")
            edges.add_edges("isa", [uid_of[cid]], [uid_of[super_name]], source="人写")
    for pid in tbox.properties:
        _ensure(pid, "属性概念", 1, "人写")
    for etype in tbox.event_types:
        _ensure(etype, "事件类", 1, "人写")

    # ABox：实体 → 概念实例 + isa + has_property（值入边列）。
    for entry in abox.get("entities", []):
        eid = str(entry["id"])
        _ensure(eid, "概念实例", 0, "标注")
        edges.add_edges("isa", [uid_of[eid]], [uid_of[str(entry["class"])]], source="标注")
        for prop, value in (entry.get("facts") or {}).items():
            edges.add_edges(
                "has_property",
                [uid_of[eid]],
                [uid_of[str(prop)]],
                source="标注",
                value=[_fact_value(value)],
            )

    # ABox：事件 → 事件实例（measure=t）+ isa 事件类 + compose 参与者（role 边列）。
    events = abox.get("events", [])
    if events:
        names = [f"event@{entry['t']}" for entry in events]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise SchemaValidationError(f"事件名冲突（同一 t 需加 id 区分）：{sorted(dup)}。")
        types = [str(entry["type"]) for entry in events]
        ts = [int(entry["t"]) for entry in events]
        levels = [0] * len(events)
        new_uids = nodes.add_nodes(names, ["事件实例"] * len(events), levels, measure=ts, source="标注")
        for name, uid in zip(names, new_uids):
            uid_of[name] = int(uid)
        event_uids = [uid_of[n] for n in names]
        edges.add_edges("isa", event_uids, [uid_of[tp] for tp in types], source="标注")
        src_list: list[int] = []
        dst_list: list[int] = []
        role_list: list[str] = []
        for entry, euid in zip(events, event_uids):
            for role in ("actor", "object", "target"):
                if role in entry:
                    participant = str(entry[role])
                    if participant not in uid_of:
                        raise SchemaValidationError(f"事件参与者 {participant} 不是已声明实体。")
                    src_list.append(euid)
                    dst_list.append(uid_of[participant])
                    role_list.append(role)
        if src_list:
            edges.add_edges("compose", src_list, dst_list, source="标注", role=role_list)

    # ABox：relations → K2 对应表；端点缺失则补建派生实例节点。
    for entry in abox.get("relations", []):
        src, dst, etype = str(entry["src"]), str(entry["dst"]), str(entry["type"])
        for side_name in (src, dst):
            if side_name not in uid_of:
                _ensure(side_name, "概念实例", 0, "派生")
        edges.add_edges(etype, [uid_of[src]], [uid_of[dst]], source="标注")

    return LoadedKnowledgeBase(tbox=tbox, nodes=nodes, edges=edges, uid_of=uid_of)


def load_knowledge_base(
    tbox_path: str | Path,
    abox_path: str | Path,
    *,
    capacity: int = 1024,
) -> LoadedKnowledgeBase:
    """K3 `KnowledgeBase.load(tbox_path, abox_path)` 的 T3 实现入口。

    Args:
        tbox_path: D1 TBox YAML 路径。
        abox_path: D2 ABox YAML 路径。
        capacity: U 核各表初始容量。

    Returns:
        LoadedKnowledgeBase: 装载完成的 U 核。

    Raises:
        SchemaValidationError: 任一文件不符合契约时抛出。

    Examples:
        >>> kb = load_knowledge_base("tbox.yaml", "abox.yaml")  # doctest: +SKIP
        >>> ("isa", "instance_a", "ClassB") in kb.project_facts()  # doctest: +SKIP
        True
    """
    tbox = load_tbox(tbox_path)
    abox = read_yaml(abox_path)
    validate_abox(abox, tbox, abox_path)
    return build_u_core(tbox, abox, capacity=capacity)
