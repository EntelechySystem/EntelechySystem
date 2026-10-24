"""ECS 最小 U 核（本体用途子集 · V0）。

设计真源：ES 总设计 §三（K1 节点列 / K2 四类边 / K3 霍恩读接口 + D1 TBox / D2 ABox）。
本包只实现「窄腰」结构子集：节点 + compose / isa / has_property / part_of 四类边。

当前进度：
- T1（M1，2026-10-24 完成）：`pool.py`（K1）+ `edges.py`（K2）。
- T3（M2，2026-10-24 完成）：`schema.py`（D1/D2 加载与校验），对 SS 的契约交付物。
- T2（2026-10-24 完成）：`horn.py`（K3 解释器：load / holds / query / explain）。
- T4（M4）：换皮检验 + F1–F6 收口。

纪律（总设计 §3.1 / §五）：机制领域中立，剧情词只进数据文件；
不 import scene-kit / MathEngineResearch / LLM。
"""

from EntelechySystem.Programs.ElementalConceptionSystem.u_core.edges import (
    EDGE_ATTR_DTYPES,
    EDGE_CUSTOM_ATTR_DTYPES,
    EDGE_KINDS,
    EDGE_TABLE_NAMES,
    UEdgeStore,
)
from EntelechySystem.Programs.ElementalConceptionSystem.u_core.horn import (
    KnowledgeBase,
    ProofTrace,
)
from EntelechySystem.Programs.ElementalConceptionSystem.u_core.pool import (
    NODE_ATTR_DTYPES,
    U_TYPES,
    UNodePool,
)
from EntelechySystem.Programs.ElementalConceptionSystem.u_core.schema import (
    SUPPORTED_SCHEMA_VERSION,
    Axiom,
    LoadedKnowledgeBase,
    SchemaValidationError,
    TBox,
    load_knowledge_base,
    load_tbox,
)

__all__ = [
    "EDGE_ATTR_DTYPES",
    "EDGE_CUSTOM_ATTR_DTYPES",
    "EDGE_KINDS",
    "EDGE_TABLE_NAMES",
    "NODE_ATTR_DTYPES",
    "SUPPORTED_SCHEMA_VERSION",
    "Axiom",
    "KnowledgeBase",
    "LoadedKnowledgeBase",
    "ProofTrace",
    "SchemaValidationError",
    "TBox",
    "U_TYPES",
    "UEdgeStore",
    "UNodePool",
    "load_knowledge_base",
    "load_tbox",
]
