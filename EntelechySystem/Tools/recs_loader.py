"""RECS 类加载器（公共位置）。

M0-a 拍板（2026-10-24）：`load_recs_classes()` 从
`Libraries/ModelsLibrary/model_111_numpy/recs_relation_adapter.py` 上移到本公共模块，
原适配器改为调用这里，回退逻辑全仓库只保留一份。

优先从当前 Python 环境导入 `recs`（依赖 `relation-entity-component-system-kit`
editable 安装）；若不可用，则向上查找工作区内同级的
`relation-entity-component-system` 源码目录作为回退路径。
"""

from __future__ import annotations

from pathlib import Path
import sys

# RECS 源码仓库在本机工作区的目录名（用于 editable 安装缺失时的回退导入）。
RECS_REPO_NAME = "relation-entity-component-system"


def _find_recs_repo_root() -> Path | None:
    """从本文件位置向上查找同级 RECS 源码仓库目录。

    Returns:
        Path | None: 找到 `relation-entity-component-system` 目录则返回其绝对路径，
        否则返回 None。

    Examples:
        >>> from EntelechySystem.Tools.recs_loader import _find_recs_repo_root
        >>> root = _find_recs_repo_root()  # 本机应指向同级 RECS 仓库
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / RECS_REPO_NAME
        if candidate.is_dir():
            return candidate
    return None


def load_recs_classes() -> tuple[type, type]:
    """加载 RECS 与 Relation 类。

    优先从当前 Python 环境导入 `recs`；若不可用则回退到工作区同级
    `relation-entity-component-system` 源码路径。

    Returns:
        tuple[type, type]: `(RECS, Relation)` 类对象。

    Raises:
        ModuleNotFoundError: 当环境导入与源码回退均失败时抛出。

    Examples:
        >>> from EntelechySystem.Tools.recs_loader import load_recs_classes
        >>> RECS, Relation = load_recs_classes()
    """
    try:
        from recs import RECS, Relation

        return RECS, Relation
    except ModuleNotFoundError:
        candidate = _find_recs_repo_root()
        if candidate is not None and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))

        from recs import RECS, Relation

        return RECS, Relation
