"""U 核 T1 用例：K1 节点列 + K2 四类边的批量写入与读回。

微案例不依赖剧情（总设计 §3.1「机制与数据分离」）：
用「猫 + 头 → 猫头」「猫头 + 鹰 → 猫头鹰」验证 compose 递归与子单元复用，
这些是语言层级节点（词 / 短语），不是《猫和老鼠》剧情实例。
"""

from __future__ import annotations

import numpy as np

from EntelechySystem.Programs.ElementalConceptionSystem.u_core import (
    EDGE_KINDS,
    EDGE_TABLE_NAMES,
    NODE_ATTR_DTYPES,
    U_TYPES,
    UEdgeStore,
    UNodePool,
)


def _build_micro_case() -> tuple[UNodePool, UEdgeStore, dict[str, int]]:
    """构造 T1 微案例：语言层级节点与 compose 递归链。

    Returns:
        tuple[UNodePool, UEdgeStore, dict[str, int]]:
            节点池、边表与「名称 -> uid」映射。
    """
    pool = UNodePool(capacity=16)
    edges = UEdgeStore(capacity=16)
    uids = pool.add_nodes(
        names=["猫", "头", "鹰", "猫头", "猫头鹰"],
        u_types=["词", "词", "词", "短语", "短语"],
        levels=[1, 1, 1, 2, 2],
    )
    uid = {name: int(uid) for name, uid in zip(["猫", "头", "鹰", "猫头", "猫头鹰"], uids)}

    # compose 方向：复合 → 成分。
    edges.add_edges("compose", [uid["猫头"], uid["猫头"]], [uid["猫"], uid["头"]])
    edges.add_edges("compose", [uid["猫头鹰"], uid["猫头鹰"]], [uid["猫头"], uid["鹰"]])
    return pool, edges, uid


def test_add_nodes_returns_uids_and_columns_read_back() -> None:
    """K1：批量写入后各列可整列读回，dtype 与 schema 一致。"""
    pool = UNodePool(capacity=8)
    uids = pool.add_nodes(
        names=["猫", "头"],
        u_types=["词", "词"],
        levels=[1, 1],
        pos=["N", "N"],
        measure=0.5,
        source="人写",
    )
    assert uids.shape == (2,)
    assert pool.node_count == 2

    records = pool.records(uids)
    assert list(records["name"]) == ["猫", "头"]
    assert list(records["u_type"]) == ["词", "词"]
    assert records["level"].dtype == np.int8
    assert records["measure"].dtype == np.float32
    assert np.all(records["valid_from"] == 0)
    assert np.all(records["o"])


def test_add_nodes_rejects_unknown_u_type() -> None:
    """K1：`u_type` 必须落在允许取值表内（不是剧情枚举，是层级枚举）。"""
    pool = UNodePool(capacity=8)
    assert "概念类" in U_TYPES
    try:
        pool.add_nodes(["x"], ["剧情角色"], [1])
    except ValueError as exc:
        assert "非法 u_type" in str(exc)
    else:  # pragma: no cover - 校验失效时进入
        raise AssertionError("非法 u_type 未被拒绝")


def test_uid_by_name_uses_numpy_string_compare() -> None:
    """K1：字符串列比较走 NumPy 逐元素比较（RECS 规范），命中与未命中都覆盖。"""
    pool = UNodePool(capacity=8)
    uids = pool.add_nodes(["猫头"], ["短语"], [2])
    assert pool.uid_by_name("猫头") == int(uids[0])
    assert pool.uid_by_name("不存在") is None
    assert np.array_equal(pool.uids_by_names(["猫头"]), uids)


def test_four_edge_tables_exist_and_batch_roundtrip() -> None:
    """K2：四类边各一张表，批量写入后可读回（四类边均可写可读）。"""
    pool = UNodePool(capacity=8)
    edges = UEdgeStore(capacity=8)
    uid_values = pool.add_nodes(
        names=["猫_个体", "动物", "size", "small", "头", "身体"],
        u_types=["词", "概念类", "属性概念", "属性概念", "词", "词"],
        levels=[1, 2, 1, 1, 1, 1],
    )
    uids = [int(v) for v in uid_values]

    # isa：下位 → 上位；has_property：主体 → 属性/值；part_of：部分 → 整体。
    edges.add_edges("isa", [uids[0]], [uids[1]], source="标注")
    edges.add_edges("has_property", [uids[0]], [uids[3]])
    edges.add_edges("part_of", [uids[4]], [uids[5]])
    compose_pairs = edges.add_edges("compose", [uids[0]], [uids[4]])

    assert set(EDGE_TABLE_NAMES.values()) == {"u_compose", "u_isa", "u_has_property", "u_part_of"}
    for kind in EDGE_KINDS:
        assert edges.edge_count(kind) == 1, f"{kind} 应恰有 1 条边"
    assert edges.has_edge("isa", uids[0], uids[1])
    assert np.array_equal(edges.targets("has_property", uids[0]), np.asarray([uids[3]]))
    assert np.array_equal(edges.sources("part_of", uids[5]), np.asarray([uids[4]]))
    assert edges.relation("compose").name == "u_compose"
    assert compose_pairs.shape == (1,)

    # 边属性列 source 可用（V0 只要求 source）。
    rel = edges.relation("isa")
    assert str(rel.d["source"][rel.size - 1]) == "标注"


def test_add_edges_is_idempotent_and_batch() -> None:
    """K2：重复 (src, dst) 对被跳过；批量接口一次写入多条。"""
    pool = UNodePool(capacity=8)
    edges = UEdgeStore(capacity=8)
    a, b, c = pool.add_nodes(["a", "b", "c"], ["词", "词", "词"], [1, 1, 1])
    first = edges.add_edges("compose", [a, a], [b, c])
    assert first.shape == (2,)
    second = edges.add_edges("compose", [a, a], [b, c])
    assert second.shape == (0,)
    assert edges.edge_count("compose") == 2


def test_remove_edges_batch() -> None:
    """K2：批量断开后边数与索引一致，索引重建正确。"""
    pool = UNodePool(capacity=8)
    edges = UEdgeStore(capacity=8)
    a, b, c = pool.add_nodes(["a", "b", "c"], ["词", "词", "词"], [1, 1, 1])
    edges.add_edges("compose", [a, a], [b, c])
    removed = edges.remove_edges("compose", [a], [b])
    assert removed == 1
    assert edges.edge_count("compose") == 1
    assert not edges.has_edge("compose", int(a), int(b))
    assert np.array_equal(edges.targets("compose", int(a)), np.asarray([c]))
    # 再删空集合不报错。
    assert edges.remove_edges("compose", [a], [a]) == 0


def test_compose_closure_recursion_and_subunit_reuse() -> None:
    """T1 出口：U(猫)+U(头)→U(猫头) 的 compose 递归；U(猫头) 被子单元复用于 U(猫头鹰)。"""
    pool, edges, uid = _build_micro_case()

    assert np.array_equal(
        np.sort(edges.targets("compose", uid["猫头"])),
        np.sort(np.asarray([uid["猫"], uid["头"]])),
    )

    closure = set(edges.compose_closure(uid["猫头鹰"]).tolist())
    assert closure == {uid["猫头鹰"], uid["猫头"], uid["鹰"], uid["猫"], uid["头"]}, "递归闭包应含两层全部成分"

    # 子单元复用：猫头既是猫头鹰的成分，自身又是复合节点。
    assert np.array_equal(edges.parents_of("compose", uid["猫头"]), np.asarray([uid["猫头鹰"]]))
    assert edges.compose_closure(uid["猫"]).tolist() == [uid["猫"]], "叶子节点闭包只有自身"


def test_disable_nodes_semantics() -> None:
    """K1：RECS 语义 remove = disable（置 o=False），行数不变、激活查询过滤。"""
    pool = UNodePool(capacity=8)
    uids = pool.add_nodes(["a", "b"], ["词", "词"], [1, 1])
    pool.disable_nodes([uids[0]])
    assert pool.node_count == 2
    assert pool.uids_by_u_type("词").tolist() == [int(uids[1])], "禁用节点不应出现在激活查询里"
