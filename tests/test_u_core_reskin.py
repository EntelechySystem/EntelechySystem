"""U 核 T4 换皮检验（总设计 F4）：换一部作品只换数据文件，内核代码零改动。

两个 fixture（u_core_v0《猫和老鼠》/ u_core_alt 民间故事换皮例）以同一 schema、
同一公理文本参数化跑同一组验收断言：只要断言随数据成立，即证明 F4。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from EntelechySystem.Programs.ElementalConceptionSystem.u_core.horn import KnowledgeBase

FIXTURE_ROOT = Path(__file__).parent / "fixtures"

# 换皮映射：两套数据的「对应概念」名称表（断言按名称参数化，逻辑同构）。
RESKIN_CASES = [
    pytest.param(
        (
            FIXTURE_ROOT / "u_core_v0",
            {
                "small_one": "jerry",
                "big_one": "tom",
                "container": "hole",
                "explosive_thing": "firecracker",
                "class_small": "Mouse",
                "class_big": "Cat",
                "outer": "living_room",
            },
        ),
        id="tom_jerry_v0",
    ),
    pytest.param(
        (
            FIXTURE_ROOT / "u_core_alt",
            {
                "small_one": "rabbit",
                "big_one": "fox",
                "container": "burrow",
                "explosive_thing": "firework",
                "class_small": "Rabbit",
                "class_big": "Fox",
                "outer": "meadow",
            },
        ),
        id="folk_rabbit_fox",
    ),
]


@pytest.fixture(params=RESKIN_CASES)
def reskin(request) -> tuple[KnowledgeBase, dict[str, str]]:
    """对每套换皮数据各建一个知识库。

    Returns:
        tuple[KnowledgeBase, dict[str, str]]: 知识库与对应概念名称表。
    """
    fixture_dir, names = request.param
    kb = KnowledgeBase.load(fixture_dir / "tbox.yaml", fixture_dir / "abox.yaml")
    return kb, names


def test_reskin_same_assertions_both_works(reskin) -> None:
    """F4/F2：同一组断言在两部作品上零改动全成立。"""
    kb, n = reskin
    assert kb.holds(f"isa({n['small_one']}, {n['class_small']})")
    assert kb.holds(f"isa({n['big_one']}, Agent)"), "isa 传递闭包"
    assert kb.holds(f"part_of({n['container']}, {n['outer']})")
    assert kb.holds(f"has_property({n['explosive_thing']}, explosive, true)")
    assert kb.holds(f"can_enter({n['small_one']}, {n['container']})")
    assert not kb.holds(f"can_enter({n['big_one']}, {n['container']})"), "闭世界"
    assert [b["X"] for b in kb.query(f"can_enter(X, {n['container']})")] == [n["small_one"]]


def test_reskin_explain_identical_axiom_id(reskin) -> None:
    """推导轨迹在两套数据上引用同一公理编号——规则属数据，机制未变。"""
    kb, n = reskin
    trace = kb.explain(f"can_enter({n['small_one']}, {n['container']})")
    assert trace.rule_id == "ax_small_enters_small_hole"
