"""兼容层：教学画像字段统一由 ``mathrag.profile.SessionProfile`` 提供。

旧 ``TeachingProfile`` 的字段（阶段/目标/L1-L3/已掌握/薄弱/错误模式）已经
收敛到 ``SessionProfile.to_teaching_dict`` 与 ``profile.render_profile``。
"""
from __future__ import annotations

from .profile import SessionProfile

__all__ = ["SessionProfile"]
