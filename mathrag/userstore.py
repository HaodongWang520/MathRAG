"""兼容层：用户画像持久化统一走 ``mathrag.user_store.ProfileStore``。

旧的“每个用户一个 teaching.json / interest_centroid.npy”目录方案已经废弃；
事件、画像快照和用户 Bio 都在 ``data/profiles/profiles.sqlite``。
"""
from __future__ import annotations

from .user_store import ProfileStore

__all__ = ["ProfileStore"]
