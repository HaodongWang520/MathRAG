"""用户与交互事件的持久化（SQLite）。

回答“user_id + 交互时间戳”这一层：只存结构化事件与画像快照，不存对话正文。
表结构：
  users(user_id, bio, created_at)
  events(user_id, item_id, item_kind, event_type, ts, weight, meta)
  profiles(user_id, payload, updated_at)

事件时间统一用带时区的 ISO 8601 字符串（可排序、可解析）。
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

DEFAULT_DB = Path("data") / "profiles" / "profiles.sqlite"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class Event:
    user_id: str
    item_id: str
    item_kind: str          # query | doc
    event_type: str         # ask | click | save | skip | downvote
    ts: str
    weight: float = 1.0
    meta: dict[str, Any] | None = None
    event_id: int | None = None


class ProfileStore:
    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _conn(self):
        """事务连接：成功提交、异常回滚、始终关闭（Windows 下避免文件锁残留）。"""
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users(
                    user_id TEXT PRIMARY KEY,
                    bio TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    item_kind TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    meta TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_events_user_ts ON events(user_id, ts);
                CREATE TABLE IF NOT EXISTS profiles(
                    user_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    # ---------------- users ----------------
    def upsert_user(self, user_id: str, bio: str | None = None) -> None:
        with self._conn() as conn:
            row = conn.execute("SELECT bio FROM users WHERE user_id=?", (user_id,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO users(user_id, bio, created_at) VALUES(?,?,?)",
                    (user_id, bio or "", now_iso()),
                )
            elif bio is not None and bio != (row["bio"] or ""):
                conn.execute("UPDATE users SET bio=? WHERE user_id=?", (bio, user_id))

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
            return dict(row) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT u.user_id, u.bio, u.created_at, "
                "(SELECT COUNT(*) FROM events e WHERE e.user_id=u.user_id) AS n_events "
                "FROM users u ORDER BY u.created_at"
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------- events ----------------
    def log_event(
        self,
        user_id: str,
        item_id: str,
        item_kind: str,
        event_type: str,
        ts: str | None = None,
        weight: float = 1.0,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO events(user_id, item_id, item_kind, event_type, ts, weight, meta) "
                "VALUES(?,?,?,?,?,?,?)",
                (user_id, str(item_id), item_kind, event_type, ts or now_iso(),
                 float(weight), json.dumps(meta or {}, ensure_ascii=False)),
            )

    def events(self, user_id: str, limit: int | None = None) -> list[Event]:
        sql = "SELECT * FROM events WHERE user_id=? ORDER BY ts ASC, id ASC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._conn() as conn:
            rows = conn.execute(sql, (user_id,)).fetchall()
        out: list[Event] = []
        for r in rows:
            meta = json.loads(r["meta"]) if r["meta"] else {}
            out.append(Event(r["user_id"], r["item_id"], r["item_kind"],
                             r["event_type"], r["ts"], float(r["weight"]), meta,
                             int(r["id"])))
        return out

    def max_event_id(self, user_id: str) -> int:
        """该用户当前最大事件 id，用作画像快照的增量水位。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT MAX(id) AS max_id FROM events WHERE user_id=?", (user_id,)
            ).fetchone()
            return int(row["max_id"] or 0) if row else 0

    # ---------------- profiles ----------------
    def save_profile(self, user_id: str, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, ensure_ascii=False)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO profiles(user_id, payload, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET payload=excluded.payload, updated_at=excluded.updated_at",
                (user_id, text, now_iso()),
            )

    def load_profile(self, user_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT payload, updated_at FROM profiles WHERE user_id=?", (user_id,)
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload"])
            payload["_updated_at"] = row["updated_at"]
            return payload

    def delete_profile(self, user_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM profiles WHERE user_id=?", (user_id,))

    def delete_user(self, user_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM events WHERE user_id=?", (user_id,))
            conn.execute("DELETE FROM profiles WHERE user_id=?", (user_id,))
            conn.execute("DELETE FROM users WHERE user_id=?", (user_id,))
