"""EXP_040 ConceptNet 手工概念网 · 结构化记录工具。

设计要点（必读）：

1. **本脚本不存节点内容**。节点与边的一切真相在 vault 的 Markdown 里
   （`ES_ConceptNet_20261106_010/01_节点/*.md`）。本脚本只读取它们、**计算指标**、
   写入数据库。数据库里只有「关于网的测量」，没有「网本身」。
   理由：节点若在 md 与 db 各存一份即为双真相源，手改 md 后忘跑同步就永久漂移。

2. **数据库放笔记区**，与「妈妈日记」同处（主任指定）：
   `<笔记区>/Projects/生机系统/experiments/EXP_040_词典分解概念网/db/conceptnet.db`

3. **journal_mode=DELETE**，不用 WAL。因为该库在 iCloud 目录下，
   WAL 会产生 `-wal` / `-shm` 侧车文件，iCloud 只同步一半即损坏。
   DELETE 模式是单文件回滚日志，且本库一天仅写数行，无并发压力。

4. 表只有两张，故意做窄：`批次` + `测量`。新增字段须先证明它测的是
   「网的指标」而非「网的内容」。

用法::

    python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db init
    python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db new-batch --label "第一批" --note "水→凉/流/喝"
    python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db scan --batch 1
    python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db report
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------

#: vault 根。可用环境变量 CONCEPTNET_VAULT 覆盖。
DEFAULT_VAULT = Path(
    "/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/"
    "ES_ConceptNet_20261106_010"
)

#: 数据库所在目录（笔记区实验文件夹下的 db/）。
DEFAULT_DB = Path(
    "/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/"
    "ES_notebook/Projects/生机系统/experiments/EXP_040_词典分解概念网/db/conceptnet.db"
)

#: 节点目录（相对 vault 根）。
#: vault 内只允许四个目录：nodes / input / output / know（2026-11-07 主任裁定）。
#: 大脑里只允许有知识网本体，不得有其他任何东西。
NODE_DIR = "nodes"

#: vault 允许存在的目录白名单。
ALLOWED_DIRS = {"nodes", "input", "output", "know"}

#: 待补目录。**已移出 vault**，改在笔记区实验文件夹下（大脑里不能放"欠的债"清单）。
DEFAULT_PENDING = Path(
    "/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/"
    "ES_notebook/Projects/生机系统/experiments/EXP_040_词典分解概念网/待补"
)

#: 建库说明与规范已移出 vault，此目录仅作历史留底。
DEFAULT_ARCHIVE_NOTE = (
    "/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/"
    "ES_notebook/Projects/生机系统/experiments/EXP_040_词典分解概念网/规范/vault原内容"
)


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


def _strip_code_blocks(text: str) -> str:
    """剥离 Markdown 围栏代码块。

    代码块内的 `[[示例]]` 是书写示例，不是真实双链，必须排除，
    否则孤儿率与边数统计会虚高。

    Args:
        text: 原始 Markdown 文本。

    Returns:
        str: 代码块内容被移除后的文本。
    """
    kept: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if not in_code:
            kept.append(line)
    return "\n".join(kept)


def _parse_node(path: Path) -> tuple[str, set[str]]:
    """解析单个节点文件，返回名称与它指向的目标名集合。

    Args:
        path: 节点 Markdown 文件路径。

    Returns:
        tuple[str, set[str]]: (节点名, 出链目标名集合)。节点名取文件名主干。
    """
    text = _strip_code_blocks(path.read_text(encoding="utf-8"))
    targets = set(re.findall(r"\[\[([^\]|#]+)", text))
    return path.stem, {t.strip() for t in targets if t.strip()}


def scan_vault(vault: Path, pending_dir: Optional[Path] = None) -> dict[str, object]:
    """扫描 vault，计算本批的网指标。

    vault 的节点在 `nodes/` 子目录下（vault 根允许 nodes/input/output/know 四个目录）。

    Args:
        vault: vault 根目录。
        pending_dir: 待补目录（位于笔记区，不在 vault 内）；None 表示不计。

    Returns:
        dict: 含 nodes / edges / orphans / unresolved / closure 等键的测量结果。

    Raises:
        FileNotFoundError: 节点目录不存在时抛出。
    """
    node_dir = vault / NODE_DIR
    if not node_dir.is_dir():
        raise FileNotFoundError(f"节点目录不存在：{node_dir}")

    nodes: dict[str, set[str]] = {}
    for path in sorted(node_dir.glob("*.md")):
        name, targets = _parse_node(path)
        nodes[name] = targets

    names = set(nodes)

    # 待补文件的主干名（指向它们不算「未解析」——那是记账，不是缺概念）。
    # 口径：只统计 `待补-*.md`，排除 README 等说明文件。
    pending_stems: set[str] = set()
    pending = 0
    if pending_dir is not None and pending_dir.is_dir():
        pending_files = [p for p in pending_dir.glob("待补-*.md")]
        pending = len(pending_files)
        pending_stems = {p.stem for p in pending_files}

    # 边：仅统计两端都在网内的（内链）。指向网外的记作 unresolved。
    edges: set[tuple[str, str]] = set()
    unresolved: set[str] = set()
    for src, targets in nodes.items():
        for dst in targets:
            if dst in names:
                if dst != src:
                    edges.add((src, dst))
            elif dst not in pending_stems:
                unresolved.add(dst)

    # 入度：谁被引用
    indeg: dict[str, int] = {n: 0 for n in names}
    for _, dst in edges:
        indeg[dst] += 1
    orphans = sorted(n for n, d in indeg.items() if d == 0)

    return {
        "节点数": len(names),
        "边数": len(edges),
        "孤儿数": len(orphans),
        "孤儿名单": "、".join(orphans),
        "未解析目标数": len(unresolved),
        "未解析名单": "、".join(sorted(unresolved)),
        "待补文件数": pending,
        "闭合率": round((len(names) - len(orphans)) / len(names), 4) if names else 0.0,
        "边均节点": round(len(edges) / len(names), 4) if names else 0.0,
    }


# ---------------------------------------------------------------------------
# vault 纯度守卫
# ---------------------------------------------------------------------------

#: vault 根允许出现的文件后缀（只允许节点 md）。
ALLOWED_SUFFIXES = {".md"}

#: 允许存在的隐藏项（Obsidian 自身配置，非内容）。
ALLOWED_HIDDEN = {".obsidian", ".trash", ".DS_Store", ".gitignore"}


def check_purity(vault: Path) -> int:
    """检查 vault 是否只含知识网本体。

    **判据（2026-11-07 主任裁定）**：大脑里只允许有知识网。故 vault 根下
    只允许 `nodes` / `input` / `output` / `know` 四个目录，不得有散落文件、
    不得有其他目录。

    Args:
        vault: vault 根目录。

    Returns:
        int: 0 表示纯净；1 表示发现越界内容。
    """
    if not vault.is_dir():
        print(f"❌ vault 不存在：{vault}")
        return 1

    bad_dirs: list[str] = []
    bad_files: list[str] = []
    for entry in sorted(vault.iterdir()):
        name = entry.name
        if name in ALLOWED_HIDDEN:
            continue
        if entry.is_dir():
            if name not in ALLOWED_DIRS:
                bad_dirs.append(name)
        else:
            bad_files.append(name)

    missing = sorted(ALLOWED_DIRS - {e.name for e in vault.iterdir() if e.is_dir()})

    if not bad_dirs and not bad_files and not missing:
        n = len(list((vault / NODE_DIR).glob("*.md")))
        print(f"✅ vault 纯净：四目录齐全，{n} 个节点，无越界内容")
        return 0

    if bad_dirs or bad_files:
        print("❌ vault 混入了非知识网内容：")
        for d in bad_dirs:
            print(f"   [多余目录] {d}/")
        for f in bad_files:
            print(f"   [散落文件] {f}")
        print("\n→ 这些内容应移到笔记区实验文件夹：")
        print(f"   {DEFAULT_PENDING.parent}")
    if missing:
        print(f"⚠ 缺少应有目录：{' '.join(missing)}")
    return 1


# ---------------------------------------------------------------------------
# 数据库
# ---------------------------------------------------------------------------


SCHEMA = """
CREATE TABLE IF NOT EXISTS 批次 (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    日期        TEXT NOT NULL,
    序号        TEXT,
    标题        TEXT,
    备注        TEXT,
    建立时间    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS 测量 (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id      INTEGER NOT NULL REFERENCES 批次(id),
    节点数        INTEGER NOT NULL,
    边数          INTEGER NOT NULL,
    孤儿数        INTEGER NOT NULL,
    孤儿名单      TEXT,
    未解析目标数  INTEGER NOT NULL,
    未解析名单    TEXT,
    待补文件数    INTEGER NOT NULL,
    闭合率        REAL NOT NULL,
    边均节点      REAL NOT NULL,
    计算时间      TEXT NOT NULL
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """连接数据库，并强制 journal_mode=DELETE。

    Args:
        db_path: 数据库文件路径。

    Returns:
        sqlite3.Connection: 连接对象。
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    # 不用 WAL：iCloud 同步下侧车文件极易造成库损坏（见模块 docstring 第 3 点）。
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(db_path: Path) -> None:
    """建表（幂等）。

    Args:
        db_path: 数据库文件路径。
    """
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
    print(f"✅ 已初始化：{db_path}")


def new_batch(db_path: Path, label: str, note: str, seq: str) -> int:
    """开一个新批次。

    Args:
        db_path: 数据库文件路径。
        label: 批次标题。
        note: 备注。
        seq: 序号（如 010）。

    Returns:
        int: 新批次的 id。
    """
    init_db_quiet(db_path)
    conn = connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO 批次 (日期, 序号, 标题, 备注, 建立时间) VALUES (?,?,?,?,?)",
            (
                datetime.now().strftime("%Y-%m-%d"),
                seq,
                label,
                note,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
        bid = int(cur.lastrowid)
    finally:
        conn.close()
    print(f"✅ 新建批次 #{bid}：{label}")
    return bid


def init_db_quiet(db_path: Path) -> None:
    """静默建表（供内部调用，不打印）。

    Args:
        db_path: 数据库文件路径。
    """
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def save_measurement(db_path: Path, batch_id: int, m: dict) -> None:
    """把一次扫描结果写入 `测量` 表。

    Args:
        db_path: 数据库文件路径。
        batch_id: 所属批次 id。
        m: `scan_vault` 的返回值。
    """
    init_db_quiet(db_path)
    conn = connect(db_path)
    try:
        conn.execute(
            """INSERT INTO 测量
               (batch_id, 节点数, 边数, 孤儿数, 孤儿名单,
                未解析目标数, 未解析名单, 待补文件数,
                闭合率, 边均节点, 计算时间)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                batch_id,
                m["节点数"],
                m["边数"],
                m["孤儿数"],
                m["孤儿名单"],
                m["未解析目标数"],
                m["未解析名单"],
                m["待补文件数"],
                m["闭合率"],
                m["边均节点"],
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def report(db_path: Path) -> None:
    """打印批次与测量曲线。

    Args:
        db_path: 数据库文件路径。
    """
    if not db_path.exists():
        print(f"⚠ 数据库不存在：{db_path}")
        return
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """SELECT b.id, b.日期, b.序号, b.标题,
                      m.节点数, m.边数, m.孤儿数, m.未解析目标数,
                      m.待补文件数, m.闭合率, m.边均节点
               FROM 批次 b LEFT JOIN 测量 m ON m.batch_id = b.id
               ORDER BY b.id"""
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        print("（还没有批次）")
        return

    print(f"{'#':>3} {'日期':<12} {'序号':<6} {'标题':<16} "
          f"{'节点':>4} {'边':>4} {'孤儿':>4} {'未解析':>6} {'待补':>4} {'闭合率':>7} {'边/节点':>7}")
    print("-" * 92)
    for r in rows:
        bid, date, seq, title, n, e, o, u, p, clo, epn = r
        if n is None:
            print(f"{bid:>3} {date:<12} {seq or '':<6} {title or '':<16} （未扫描）")
            continue
        print(f"{bid:>3} {date:<12} {seq or '':<6} {title or '':<16} "
              f"{n:>4} {e:>4} {o:>4} {u:>6} {p:>4} {clo:>7.2%} {epn:>7.2f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表；None 表示取 sys.argv。

    Returns:
        int: 退出码。
    """
    parser = argparse.ArgumentParser(
        prog="cn_db", description="EXP_040 ConceptNet 结构化记录工具"
    )
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--pending", type=Path, default=DEFAULT_PENDING,
                        help="待补目录（在笔记区，不在 vault 内）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="初始化数据库")
    sub.add_parser("check-purity", help="检查 vault 是否混入了非节点内容")

    p_batch = sub.add_parser("new-batch", help="开一个新批次")
    p_batch.add_argument("--label", required=True)
    p_batch.add_argument("--note", default="")
    p_batch.add_argument("--seq", default="")

    p_scan = sub.add_parser("scan", help="扫描 vault 并记录一次测量")
    p_scan.add_argument("--batch", type=int, required=True)
    p_scan.add_argument("--dry-run", action="store_true", help="只打印不写库")

    sub.add_parser("report", help="打印测量曲线")

    args = parser.parse_args(argv)

    if args.cmd == "init":
        init_db(args.db)
    elif args.cmd == "check-purity":
        return check_purity(args.vault)
    elif args.cmd == "new-batch":
        new_batch(args.db, args.label, args.note, args.seq)
    elif args.cmd == "scan":
        m = scan_vault(args.vault, args.pending)
        for k, v in m.items():
            print(f"  {k}: {v}")
        if args.dry_run:
            print("（dry-run，未写库）")
        else:
            save_measurement(args.db, args.batch, m)
            print(f"✅ 已写入批次 #{args.batch}")
    elif args.cmd == "report":
        report(args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
