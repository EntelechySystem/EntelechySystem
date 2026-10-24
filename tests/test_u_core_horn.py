"""U 核 T2 用例：霍恩子句解释器（总设计 §3.5 K3 与 F2 验收事实集）。

F2 约定事实（类名按 D1 受控词表大写）：
- `isa(tom, Cat)`、`part_of(hole, living_room)`、`has_property(firecracker, explosive, true)` 成立；
- `can_enter(jerry, hole)` 经公理推导成立；
- `can_enter(tom, hole)` 查询为空（闭世界假设）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from EntelechySystem.Programs.ElementalConceptionSystem.u_core import load_knowledge_base
from EntelechySystem.Programs.ElementalConceptionSystem.u_core.horn import (
    KnowledgeBase,
    parse_horn,
    parse_literal,
)

FIXTURES = Path(__file__).parent / "fixtures" / "u_core_v0"


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    """加载 V0 fixture 并饱和推导一次（模块级共享）。"""
    return KnowledgeBase(load_knowledge_base(FIXTURES / "tbox.yaml", FIXTURES / "abox.yaml"))


def test_parse_literal_and_horn() -> None:
    """文本约定：单大写字母为变量，其余为常量；`:-` 拆头体。"""
    lit = parse_literal("has_property(X, size, S)")
    assert lit.pred == "has_property"
    assert [a.is_variable for a in lit.args] == [True, False, True]

    rule = parse_horn("ax1", "can_enter(X, Y) :- isa(X, Agent), le(S, M)")
    assert rule.head.pred == "can_enter"
    assert len(rule.body) == 2
    assert rule.body[1].pred == "le"


def test_f2_asserted_facts(kb: KnowledgeBase) -> None:
    """F2 前半：投影事实（含 isa 传递闭包）成立。"""
    assert kb.holds("isa(tom, Cat)")
    assert kb.holds("isa(Cat, Agent)")
    assert kb.holds("isa(tom, Agent)"), "isa 传递闭包应推出 tom isa Agent"
    assert kb.holds("part_of(hole, living_room)")
    assert kb.holds("has_property(firecracker, explosive, true)")


def test_f2_derived_fact(kb: KnowledgeBase) -> None:
    """F2 中：公理推出 can_enter(jerry, hole)。"""
    assert kb.holds("can_enter(jerry, hole)")
    assert kb.holds("can_enter(jerry, hole)"), "推导结果应稳定（不动点）"


def test_f2_closed_world_negative(kb: KnowledgeBase) -> None:
    """F2 后半 + 闭世界：can_enter(tom, hole) 不成立，变量查询无解。"""
    assert not kb.holds("can_enter(tom, hole)")
    assert list(kb.query("can_enter(tom, hole)")) == []
    solutions = [b["X"] for b in kb.query("can_enter(X, hole)")]
    assert solutions == ["jerry"], f"闭世界下唯一解应为 jerry，实际 {solutions}"


def test_explain_lists_axioms_and_facts(kb: KnowledgeBase) -> None:
    """K3：explain 能列出所用公理与前提事实（F6 的解释轨迹基础）。"""
    trace = kb.explain("can_enter(jerry, hole)")
    assert trace.kind == "derived"
    assert trace.rule_id == "ax_small_enters_small_hole"
    premise_texts = [p.fact for p in trace.premises]
    assert "isa(jerry, Agent)" in premise_texts
    assert "has_property(jerry, size, small)" in premise_texts
    assert "has_property(hole, max_pass_size, small)" in premise_texts
    # base 事实的解释就是单节点。
    base_trace = kb.explain("part_of(hole, living_room)")
    assert base_trace.kind == "base"
    assert base_trace.premises == []
    assert len(base_trace.as_lines()) == 1


def test_explain_rejects_non_fact(kb: KnowledgeBase) -> None:
    """闭世界：不成立的事实不能 explain。"""
    with pytest.raises(KeyError):
        kb.explain("can_enter(tom, hole)")


def test_holds_rejects_variables(kb: KnowledgeBase) -> None:
    """holds 只接受 ground 事实，含变量时报错引导用 query。"""
    with pytest.raises(ValueError, match="query"):
        kb.holds("can_enter(X, hole)")


def test_plan_interface_stub(kb: KnowledgeBase) -> None:
    """规划器只留接口位（N4：PDDL 属 CIS）。"""
    with pytest.raises(NotImplementedError):
        kb.plan("goal")
