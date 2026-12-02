"""兼容层：兴趣画像已合并到 ``mathrag.user_profile``。

``InterestProfile`` 现在是快照结构，事件级评估请直接用
``mathrag.user_profile.build_interest``；这里仅保留旧的多兴趣注意力函数。
"""
from __future__ import annotations

from .user_profile import attention_similarity

__all__ = ["attention_similarity"]
