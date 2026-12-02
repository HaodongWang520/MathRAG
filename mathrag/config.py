from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class Config:
    """薄薄的 YAML 配置包装，支持 a.b.c 取值与命令行覆盖。"""

    def __init__(self, data: dict, root: Path):
        self._d = data
        self.root = Path(root).resolve()

    @classmethod
    def load(cls, path: str | Path, root: str | Path | None = None) -> "Config":
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        base = Path(root) if root is not None else path.resolve().parent.parent
        return cls(data, base)

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self._d
        for key in dotted.split("."):
            if not isinstance(cur, dict) or key not in cur:
                return default
            cur = cur[key]
        return cur

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cur = self._d
        for key in parts[:-1]:
            nxt = cur.get(key)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[key] = nxt
            cur = nxt
        cur[parts[-1]] = value

    def path(self, key: str) -> Path:
        raw = Path(self.get(f"paths.{key}", key))
        return raw if raw.is_absolute() else self.root / raw

    def as_dict(self) -> dict:
        return copy.deepcopy(self._d)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config(root={self.root})"
