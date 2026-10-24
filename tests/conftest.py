"""pytest 公共夹具：把仓库根加入导入路径。

`EntelechySystem` 源码包位于仓库根下的同名目录，测试与脚本均以
`from EntelechySystem....` 绝对导入消费；这里统一保证仓库根可导入，
业务代码内不写路径转换逻辑。
"""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
