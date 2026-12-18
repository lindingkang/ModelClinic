"""pytest 全局配置：把项目根目录加入 sys.path，保证 `config` / `src` / `experiments` 可导入。"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)