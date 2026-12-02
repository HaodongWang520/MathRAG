"""兼容层：双画像构建已合并到 ``mathrag.user_profile``。

保留这个模块只是为了让 ``48/63`` 等旧入口继续可用；新代码请直接从
``mathrag.user_profile`` 导入 ``build_dual / save_dual``。
"""
from __future__ import annotations

from .user_profile import build_dual, save_dual

__all__ = ["build_dual", "save_dual"]
