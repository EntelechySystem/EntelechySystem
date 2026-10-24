"""K3：霍恩子句解释器（读事实 + 简单推导，闭世界）。

设计真源：总设计 §3.5。事实来源为 K1 节点 + K2 边的投影（`schema.LoadedKnowledgeBase.project_facts`，
`isa` 在投影时补传递闭包）；规则来源为 TBox `axioms` 的霍恩子句文本。

文本约定（总设计 §3.5 定稿）：
- 变量 = 单大写字母（可带数字尾缀），如 `X` / `Y` / `S` / `M1`；其余 token 一律常量。
- 内建谓词 `le(a, b)`：按 TBox `properties.range` 首次出现次序比较；任一值不在
  range 内则判为不成立。
- 闭世界假设：饱和推导后不在事实集里的 ground 事实即为不成立（如
  `can_enter(a, b)` 查询为空）。

规划器只留接口位（`plan`），PDDL 属 CIS，V0 不实现（N4）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from EntelechySystem.Programs.ElementalConceptionSystem.u_core.schema import (
    LoadedKnowledgeBase,
    load_knowledge_base,
)

# 变量 token：单大写字母 + 可选数字尾缀。
_VARIABLE_RE = re.compile(r"^[A-Z][0-9]*$")
# 谓词项：name(arg, arg, ...)。
_PREDICATE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)")


@dataclass(frozen=True)
class Term:
    """一个谓词参数项（变量或常量）。

    Args:
        text: 原始 token。
        is_variable: 是否为变量（见 `_VARIABLE_RE`）。
    """

    text: str
    is_variable: bool

    @classmethod
    def parse(cls, token: str) -> "Term":
        """按文本约定解析一个 token。

        Args:
            token: 去掉空白的参数字符串。

        Returns:
            Term: 变量或常量项。
        """
        return cls(text=token, is_variable=bool(_VARIABLE_RE.match(token)))

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Literal:
    """一个谓词字面量：pred + 参数项。

    Args:
        pred: 谓词名。
        args: 参数项元组。
    """

    pred: str
    args: tuple[Term, ...]

    def as_fact(self, bindings: dict[str, str]) -> "Literal":
        """用绑定表把变量替换为常量，返回新的 ground 字面量。

        Args:
            bindings: 变量名 → 常量值。

        Returns:
            Literal: 替换后的字面量。
        """
        args = tuple(Term(text=bindings[t.text], is_variable=False) if t.is_variable else t for t in self.args)
        return Literal(pred=self.pred, args=args)

    def __str__(self) -> str:
        return f"{self.pred}({', '.join(str(a) for a in self.args)})"


@dataclass(frozen=True)
class Rule:
    """一条霍恩子句规则 `head :- body1, body2, ...`。

    Args:
        id: 公理编号（TBox 内唯一）。
        head: 头字面量。
        body: 体字面量元组。
    """

    id: str
    head: Literal
    body: tuple[Literal, ...]


def parse_literal(text: str) -> Literal:
    """解析一个谓词字面量文本。

    Args:
        text: 形如 `has_property(X, size, S)` 的字符串。

    Returns:
        Literal: 解析结果。

    Raises:
        ValueError: 文本不符合 `name(arg, ...)` 形式时抛出。
    """
    m = _PREDICATE_RE.search(text.strip())
    if not m:
        raise ValueError(f"无法解析谓词：{text!r}")
    pred = m.group(1)
    raw_args = [a.strip() for a in m.group(2).split(",")] if m.group(2).strip() else []
    return Literal(pred=pred, args=tuple(Term.parse(a) for a in raw_args))


def _split_top_level(text: str) -> list[str]:
    """按顶层逗号切分谓词序列（括号内的逗号不分）。

    Args:
        text: 逗号分隔的字面量序列文本。

    Returns:
        list[str]: 各字面量文本（去空白、去空项）。
    """
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def parse_horn(axiom_id: str, text: str) -> Rule:
    """解析一条霍恩子句文本为规则。

    Args:
        axiom_id: 公理编号。
        text: 形如 `head :- b1, b2` 或纯 `head`（事实型公理）的文本。

    Returns:
        Rule: 解析结果。

    Raises:
        ValueError: 头或体存在无法解析的项时抛出。
    """
    if ":-" in text:
        head_text, body_text = text.split(":-", 1)
        body = tuple(parse_literal(part) for part in _split_top_level(body_text))
    else:
        head_text, body = text, ()
    return Rule(id=axiom_id, head=parse_literal(head_text), body=body)


@dataclass
class ProofTrace:
    """一个事实的推导轨迹（explain 返回值）。

    Args:
        fact: 被解释的 ground 字面量文本。
        kind: `base`（K1/K2 投影的事实）或 `derived`（规则推导）。
        rule_id: 推导所用公理编号；base 事实为 None。
        premises: 前提事实的轨迹列表；base 事实为空列表。
    """

    fact: str
    kind: str
    rule_id: Optional[str] = None
    premises: list["ProofTrace"] = field(default_factory=list)

    def as_lines(self, indent: int = 0) -> list[str]:
        """把轨迹渲染为缩进文本行（人类可读）。

        Args:
            indent: 当前缩进层级。

        Returns:
            list[str]: 文本行。
        """
        prefix = "  " * indent
        label = f"{prefix}{self.fact} [{'公理 ' + self.rule_id if self.kind == 'derived' else '事实'}]"
        lines = [label]
        for p in self.premises:
            lines.extend(p.as_lines(indent + 1))
        return lines


class KnowledgeBase:
    """K3 读接口：`load / holds / query / explain`（领域中立命名）。

    SS 只通过本类消费 U 核与数据，不直接触达 RECS 表（F6）。

    Args:
        kb: 已装载的 `LoadedKnowledgeBase`（schema 层产物）。
    """

    def __init__(self, kb: LoadedKnowledgeBase) -> None:
        self._kb = kb
        self._rules = [parse_horn(a.id, a.horn) for a in kb.tbox.axioms]
        self._value_order = self._build_value_order(kb)
        self._proofs: dict[str, Rule] = {}
        self._facts: set[str] = set()
        self._literal_index: dict[str, Literal] = {}
        self._saturate()

    # ------------------------------- 装载 -------------------------------
    @classmethod
    def load(cls, tbox_path: str | Path, abox_path: str | Path) -> "KnowledgeBase":
        """`kb = KnowledgeBase.load(tbox_path, abox_path)`（总设计 §3.5 接口）。

        Args:
            tbox_path: D1 TBox YAML 路径。
            abox_path: D2 ABox YAML 路径。

        Returns:
            KnowledgeBase: 完成饱和推导的知识库。

        Raises:
            SchemaValidationError: 数据不符合契约时由 schema 层抛出。
        """
        return cls(load_knowledge_base(tbox_path, abox_path))

    @staticmethod
    def _build_value_order(kb: LoadedKnowledgeBase) -> dict[str, int]:
        """按 TBox properties.range 首次出现次序构造内建 `le` 的比较序。

        Args:
            kb: 装载后的知识库。

        Returns:
            dict[str, int]: 值 → 次序（越小越「小」）。
        """
        order: dict[str, int] = {}
        for rng in kb.tbox.properties.values():
            for v in rng:
                order.setdefault(v, len(order))
        return order

    # ------------------------------- 推导 -------------------------------
    def _base_literals(self) -> list[Literal]:
        """把 K1/K2 投影为 ground 字面量，并对 `isa` 补传递闭包。

        Returns:
            list[Literal]: 基础事实字面量。
        """
        facts: set[tuple] = set()
        for tup in self._kb.project_facts():
            pred, args = tup[0], tup[1:]
            if pred == "compose":
                # compose 的 role 不进入谓词事实本体（事件子图另查）；保留三元组用于投影可读。
                facts.add((pred, args[0], args[1]))
            else:
                facts.add((pred, *args))
        # isa 传递闭包（本体机制，非剧情特例）。
        isa_pairs = {(t[1], t[2]) for t in facts if t[0] == "isa" and len(t) == 3}
        changed = True
        while changed:
            changed = False
            extended = {(x, z) for (x, y) in isa_pairs for (y2, z) in isa_pairs if y == y2}
            new = extended - isa_pairs
            if new:
                isa_pairs |= new
                changed = True
        for a, b in isa_pairs:
            facts.add(("isa", a, b))
        return [Literal(pred=p, args=tuple(Term(text=v, is_variable=False) for v in vs)) for p, *vs in facts]

    def _matches(self, lit: Literal, fact: Literal, bindings: dict[str, str]) -> Optional[dict[str, str]]:
        """把字面量模式与一个 ground 事实做单向匹配。

        Args:
            lit: 规则体中的字面量（可含变量）。
            fact: ground 事实。
            bindings: 现有变量绑定。

        Returns:
            Optional[dict[str, str]]: 扩展后的绑定；不匹配返回 None。
        """
        if lit.pred != fact.pred or len(lit.args) != len(fact.args):
            return None
        nb = dict(bindings)
        for pattern, actual in zip(lit.args, fact.args):
            if pattern.is_variable:
                if nb.setdefault(pattern.text, actual.text) != actual.text:
                    return None
            elif pattern.text != actual.text:
                return None
        return nb

    def _builtin(self, lit: Literal, bindings: dict[str, str]) -> bool:
        """求值内建谓词（V0 只有 `le`）。

        Args:
            lit: 内建字面量。
            bindings: 变量绑定。

        Returns:
            bool: 内建谓词是否成立。
        """
        ground = lit.as_fact(bindings)
        if ground.pred != "le" or len(ground.args) != 2:
            raise ValueError(f"不支持的谓词：{ground}")
        a, b = (arg.text for arg in ground.args)
        if a not in self._value_order or b not in self._value_order:
            return False
        return self._value_order[a] <= self._value_order[b]

    def _saturate(self) -> None:
        """前向链接到不动点：规则体逐条匹配事实集，头事实入集并记轨迹。"""
        facts: set[str] = set()
        index: dict[str, Literal] = {}
        for lit in self._base_literals():
            facts.add(str(lit))
            index[str(lit)] = lit
        changed = True
        while changed:
            changed = False
            for rule in self._rules:
                for bindings in self._satisfy_body(rule.body, index):
                    head = str(rule.head.as_fact(bindings))
                    if head not in facts:
                        facts.add(head)
                        index[head] = rule.head.as_fact(bindings)
                        self._proofs[head] = rule
                        changed = True
        self._facts = facts
        self._literal_index = index

    def _satisfy_body(self, body: tuple[Literal, ...], index: dict[str, Literal]) -> Iterator[dict[str, str]]:
        """深度优先枚举规则体的全部满足绑定。

        Args:
            body: 规则体字面量元组。
            index: 当前 ground 事实集。

        Yields:
            dict[str, str]: 每次成功的变量绑定。
        """
        def rec(i: int, bindings: dict[str, str]) -> Iterator[dict[str, str]]:
            if i == len(body):
                yield bindings
                return
            lit = body[i]
            if lit.pred == "le":
                if self._builtin(lit, bindings):
                    yield from rec(i + 1, bindings)
                return
            # 快照迭代：饱和过程中 index 会被追加新事实，生成器消费期间不允许字典变尺寸。
            for fact in list(index.values()):
                nb = self._matches(lit, fact, bindings)
                if nb is not None:
                    yield from rec(i + 1, nb)

        yield from rec(0, {})

    # ------------------------------- 读接口 -------------------------------
    def holds(self, fact: str) -> bool:
        """判断一个 ground 事实是否成立（闭世界：推导不到即 False）。

        Args:
            fact: 谓词文本，如 `can_enter(entity_a, target_b)`。

        Returns:
            bool: 是否成立。

        Raises:
            ValueError: 文本含变量时抛出（holds 只接受 ground 事实）。
        """
        lit = parse_literal(fact)
        if any(a.is_variable for a in lit.args):
            raise ValueError("holds 只接受 ground 事实；含变量请改用 query。")
        return str(lit) in self._facts

    def query(self, goal: str) -> Iterator[dict[str, str]]:
        """按目标模式查询变量绑定（闭世界：只枚举成立解）。

        Args:
            goal: 谓词文本，可含变量，如 `can_enter(X, hole)`。

        Yields:
            dict[str, str]: 变量 → 常量绑定。

        Examples:
            >>> kb = KnowledgeBase.load("tbox.yaml", "abox.yaml")  # doctest: +SKIP
            >>> [b["X"] for b in kb.query("can_enter(X, target_1)")]  # doctest: +SKIP
            ['entity_a']
        """
        pattern = parse_literal(goal)
        for fact in self._literal_index.values():
            bindings = self._matches(pattern, fact, {})
            if bindings is not None:
                yield bindings

    def explain(self, fact: str) -> ProofTrace:
        """返回事实的推导轨迹：用了哪些事实与规则（公理编号）。

        Args:
            fact: ground 事实文本。

        Returns:
            ProofTrace: 轨迹树；base 事实为单节点。

        Raises:
            KeyError: 事实不成立（闭世界）时抛出。
        """
        lit = parse_literal(fact)
        key = str(lit)
        if key not in self._facts:
            raise KeyError(f"事实不成立（闭世界）：{fact}")
        if key not in self._proofs:
            return ProofTrace(fact=key, kind="base")
        rule = self._proofs[key]
        premises: list[ProofTrace] = []
        for body_lit in rule.body:
            if body_lit.pred == "le":
                continue
            premises.append(self.explain(str(body_lit.as_fact(self._bindings_for(key, rule)))))
        return ProofTrace(fact=key, kind="derived", rule_id=rule.id, premises=premises)

    def _bindings_for(self, head_key: str, rule: Rule) -> dict[str, str]:
        """找回推导 head 事实时使用的绑定（explain 用；取首个可复现绑定）。

        Args:
            head_key: 已推导 head 文本。
            rule: 推导规则。

        Returns:
            dict[str, str]: 变量绑定。
        """
        for bindings in self._satisfy_body(rule.body, self._literal_index):
            if str(rule.head.as_fact(bindings)) == head_key:
                return bindings
        return {}

    def plan(self, *args, **kwargs):
        """规划器接口位（PDDL 属 CIS，V0 不实现；总设计 §3.5 / N4）。

        Raises:
            NotImplementedError: 恒抛出。
        """
        raise NotImplementedError("V0 只留接口位：规划器属 CIS（PDDL），不在 U 核范围。")

    @property
    def facts(self) -> frozenset[str]:
        """返回饱和后的全部事实文本（调试与验收用）。"""
        return frozenset(self._facts)
