"""U 核 T3 用例：D1/D2 加载、校验与映射（M2 契约交付物自证）。

fixture 即契约样例：SS 拿到的就是这两份文件 + `load_knowledge_base` 签名 +
本文件断言的事实集合（可断言事实供 P1 字段定稿与 P5 加载器）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from EntelechySystem.Programs.ElementalConceptionSystem.u_core import (
    LoadedKnowledgeBase,
    SchemaValidationError,
    load_knowledge_base,
    load_tbox,
)

FIXTURES = Path(__file__).parent / "fixtures" / "u_core_v0"


@pytest.fixture(scope="module")
def kb() -> LoadedKnowledgeBase:
    """加载 V0 fixture 作为模块级被测对象。"""
    return load_knowledge_base(FIXTURES / "tbox.yaml", FIXTURES / "abox.yaml")


def test_load_v0_fixtures_and_f1_no_side_tables(kb: LoadedKnowledgeBase) -> None:
    """F1：Cat/Mouse/Hole/Firecracker 全部由 U 节点 + K2 边表达，无旁路表。"""
    facts = kb.project_facts()
    for cls in ("Cat", "Mouse", "Hole", "Firecracker"):
        assert kb.nodes.records(kb.uid(cls))["u_type"][0] == "概念类"
    # 类间 isa 与实例 isa 都在 u_isa 边表里。
    assert ("isa", "Cat", "Agent") in facts
    assert ("isa", "tom", "Cat") in facts
    # 全部数据只存在于 UNodePool 的一张实体池与四张 Relation 表。
    assert kb.nodes.node_count == len(kb.uid_of)
    assert kb.edges.edge_count("compose") == 7  # 3 事件 × 参与者数（1+3+2）
    assert kb.edges.edge_count("part_of") == 1


def test_implicit_superclass_nodes_created(kb: LoadedKnowledgeBase) -> None:
    """isa 指向的未声明上位概念（Agent/PhysicalObject）自动补建为概念类节点。"""
    for name in ("Agent", "PhysicalObject"):
        assert kb.nodes.records(kb.uid(name))["u_type"][0] == "概念类"
        assert str(kb.nodes.records(kb.uid(name))["source"][0]) == "派生"


def test_has_property_uses_edge_value_column(kb: LoadedKnowledgeBase) -> None:
    """F2 基础事实：属性断言走 u_has_property 边 + `value` 边列，不建值节点旁路表。"""
    facts = kb.project_facts()
    assert ("has_property", "firecracker", "explosive", "true") in facts
    assert ("has_property", "hole", "max_pass_size", "small") in facts
    assert ("has_property", "jerry", "size", "small") in facts
    # 值 small 不是节点（映射约定：值存边列）。
    assert ("has_property", "tom", "size", "medium") in facts


def test_part_of_fact(kb: LoadedKnowledgeBase) -> None:
    """F2 基础事实：老鼠洞 part_of 客厅；living_room 作为关系端点被派生补建。"""
    facts = kb.project_facts()
    assert ("part_of", "hole", "living_room") in facts
    assert str(kb.nodes.records(kb.uid("living_room"))["source"][0]) == "派生"


def test_event_time_and_participants(kb: LoadedKnowledgeBase) -> None:
    """C3：事件时序子图——t 有序（measure=t）、actor/object/target 可查（compose+role）。"""
    event_uid = kb.uid("event@3")
    assert float(kb.nodes.records(event_uid)["measure"][0]) == 3.0
    assert str(kb.nodes.records(event_uid)["u_type"][0]) == "事件实例"
    facts = kb.project_facts()
    assert ("isa", "event@3", "put_into") in facts
    assert ("compose", "event@3", "tom", "actor") in facts
    assert ("compose", "event@3", "firecracker", "object") in facts
    assert ("compose", "event@3", "hole", "target") in facts
    # t 可排序读出。
    ts = sorted(
        float(v)
        for name, v in [(n, kb.nodes.records(u)["measure"][0]) for n, u in kb.uid_of.items() if n.startswith("event@")]
    )
    assert ts == [0.0, 3.0, 5.0]


def test_schema_version_required(tmp_path: Path) -> None:
    """D3：schema_version 缺失或未知版本必须明确报错，拒绝加载。"""
    bad = tmp_path / "tbox_bad.yaml"
    bad.write_text("tbox_id: x\nclasses: []\nproperties: []\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="schema_version"):
        load_tbox(bad)

    bad.write_text("schema_version: 99\ntbox_id: x\nclasses: []\nproperties: []\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="迁移"):
        load_tbox(bad)


def test_abox_rejects_uncontrolled_vocabulary(tmp_path: Path) -> None:
    """C1 约束：类 / 属性 / 事件类型越出 TBox 受控词表时逐类报错。"""
    tbox = load_tbox(FIXTURES / "tbox.yaml")

    bad_class = tmp_path / "abox_bad_class.yaml"
    bad_class.write_text(
        "schema_version: 1\nentities:\n  - {id: pikachu, class: Pokemon, facts: {}}\n", encoding="utf-8"
    )
    abox = _read(bad_class)
    with pytest.raises(SchemaValidationError, match="未在 TBox classes 声明"):
        _validate(abox, tbox, bad_class)

    bad_prop = tmp_path / "abox_bad_prop.yaml"
    bad_prop.write_text(
        "schema_version: 1\nentities:\n  - {id: tom, class: Cat, facts: {weight: 5}}\n", encoding="utf-8"
    )
    with pytest.raises(SchemaValidationError, match="未在 TBox properties 声明"):
        _validate(_read(bad_prop), tbox, bad_prop)

    bad_event = tmp_path / "abox_bad_event.yaml"
    bad_event.write_text(
        "schema_version: 1\nevents:\n  - {t: 1, type: fly, actor: tom}\n", encoding="utf-8"
    )
    with pytest.raises(SchemaValidationError, match="event_types"):
        _validate(_read(bad_event), tbox, bad_event)


def _read(path: Path) -> dict:
    """读取 YAML（测试辅助，复用 schema 层加载器）。"""
    from EntelechySystem.Programs.ElementalConceptionSystem.u_core.schema import read_yaml

    return read_yaml(path)


def _validate(abox: dict, tbox, path: Path) -> None:
    """调用 ABox 校验（测试辅助）。"""
    from EntelechySystem.Programs.ElementalConceptionSystem.u_core.schema import validate_abox

    validate_abox(abox, tbox, path)


def test_kernel_code_has_no_story_words() -> None:
    """F5：内核代码（u_core/*.py）不得出现剧情词与 LLM / scene-kit / torch / MathEngineResearch import。

    检查口径：禁用依赖只匹配真实 import 语句（说明文字中的「禁止 import」不算）；
    剧情词按词边界匹配（避免 custom/atom 之类子串误报）。
    """
    import re

    kernel_dir = (
        Path(__file__).resolve().parents[1]
        / "EntelechySystem"
        / "Programs"
        / "ElementalConceptionSystem"
        / "u_core"
    )
    import_pat = re.compile(
        r"^\s*(?:from|import)\s+(scene_kit|scene-kit|torch|langchain|openai|anthropic|MathEngineResearch|math_engine_research)\b",
        re.MULTILINE,
    )
    story_words = ("tom", "jerry", "Cat", "Mouse", "Hole", "Firecracker")
    for py in sorted(kernel_dir.glob("*.py")):
        text = py.read_text(encoding="utf-8")
        hits = import_pat.findall(text)
        assert not hits, f"{py.name} 出现禁用 import：{hits}"
        for word in story_words:
            assert not re.search(rf"\b{word}\b", text), f"{py.name} 出现剧情词 {word!r}"
