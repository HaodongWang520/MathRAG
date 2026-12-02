"""交互日志：user_id + 物品 id + 时间戳 + 事件类型。

只做两件事：把交互按行追加到 JSONL，以及把 JSONL 读回成事件列表。
不在这里做画像计算（那是 ``interest.py`` / ``teaching.py`` 的事）。
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

ISO_FMT = "%Y-%m-%dT%H:%M:%S%z"


def new_user_id(prefix: str = "u") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def parse_ts(value) -> datetime:
    """接受 datetime / ISO 字符串 / Unix 秒；统一成带时区的 datetime。"""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    text = str(value).strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class Interaction:
    user_id: str
    item_id: str
    ts: datetime
    event: str = "view"       # ask / view / click / save / like / dislike
    weight: float = 1.0       # 事件强度：收藏 2.0、点踩 -1.0
    qid: str | None = None

    def to_json(self) -> str:
        d = asdict(self)
        d["ts"] = self.ts.isoformat()
        return json.dumps(d, ensure_ascii=False)


def from_dict(d: dict) -> Interaction:
    return Interaction(
        user_id=str(d["user_id"]),
        item_id=str(d["item_id"]),
        ts=parse_ts(d["ts"]),
        event=str(d.get("event", "view")),
        weight=float(d.get("weight", 1.0)),
        qid=str(d["qid"]) if d.get("qid") is not None else None,
    )


class InteractionStore:
    """JSONL 交互日志；append-only，便于在线写入与离线回放。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, events: Iterable[Interaction]) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(self.path, "a", encoding="utf-8") as f:
            for e in events:
                f.write(e.to_json() + "\n")
                n += 1
        return n

    def load(self) -> list[Interaction]:
        if not self.path.exists():
            return []
        out: list[Interaction] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(from_dict(json.loads(line)))
                except Exception:
                    continue  # 容忍坏行，别让一行脏数据毁掉整份日志
        return out

    def by_user(self) -> dict[str, list[Interaction]]:
        groups: dict[str, list[Interaction]] = {}
        for e in self.load():
            groups.setdefault(e.user_id, []).append(e)
        for v in groups.values():
            v.sort(key=lambda x: x.ts)
        return groups
