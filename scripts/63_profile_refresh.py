"""步骤 63：按事件增量定期重建双画像快照。

用途：
- 59 已经写入 ask / click / save / skip 事件；
- 本脚本按“新增文档事件数”或“快照年龄”判断是否需要重建；
- 重建后写回 profiles 表，供 59 / 08 下次读取。

    python scripts/63_profile_refresh.py --all
    python scripts/63_profile_refresh.py --user-id u_calc
    python scripts/63_profile_refresh.py --all --dry-run
    python scripts/63_profile_refresh.py --all --force --half-life 30 --k 3
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mathrag.minilm import MinilmIndex  # noqa: E402
from mathrag.profile import estimate_tokens  # noqa: E402
from mathrag.user_profile import build_dual, save_dual  # noqa: E402
from mathrag.user_store import ProfileStore  # noqa: E402


def _bio_encoder(index_dir: Path) -> MinilmIndex | None:
    """只为 Bio 编码：用 1×384 空索引，避免加载 300k 文档向量。"""
    try:
        dim = int(np.load(index_dir / "dense_minilm.npy", mmap_mode="r").shape[1])
        return MinilmIndex(np.zeros((1, dim), dtype=np.float32), ["__bio__"])
    except Exception as exc:
        print(f"[warn] Bio 编码不可用：{exc}")
        return None


def _dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        d = datetime.fromisoformat(str(ts))
    except Exception:
        return None
    return d if d.tzinfo is not None else d.astimezone()


def _decision(store: ProfileStore, user_id: str, min_new: int,
              max_age_hours: float, force: bool) -> tuple[bool, str, int, int, float]:
    """返回 (是否重建, 原因, 新文档事件数, 新总事件数, 快照年龄小时)。"""
    profile = store.load_profile(user_id)
    events = store.events(user_id)
    if profile is None:
        return True, "no_profile", 0, len(events), 0.0

    updated = _dt(profile.get("_updated_at") or profile.get("updated_at"))
    if updated is None:
        return True, "bad_timestamp", 0, len(events), 0.0

    now = datetime.now().astimezone()
    age_hours = max(0.0, (now - updated).total_seconds() / 3600.0)
    watermark = int((profile.get("meta") or {}).get("event_watermark") or 0)
    if watermark:
        new_doc = sum(
            1 for e in events
            if e.item_kind == "doc" and e.event_type not in ("skip", "downvote")
            and e.event_id is not None and e.event_id > watermark
        )
        new_all = sum(
            1 for e in events if e.event_id is not None and e.event_id > watermark
        )
    else:
        new_doc = sum(
            1 for e in events
            if e.item_kind == "doc" and e.event_type not in ("skip", "downvote")
            and (_dt(e.ts) or updated) > updated
        )
        new_all = sum(1 for e in events if (_dt(e.ts) or updated) > updated)

    if force:
        return True, "force", new_doc, new_all, age_hours
    if not events:
        return False, "no_events", 0, 0, age_hours
    if new_doc >= min_new:
        return True, f"new_doc={new_doc}>={min_new}", new_doc, new_all, age_hours
    if age_hours >= max_age_hours:
        return True, f"age={age_hours:.1f}h>={max_age_hours:g}h", new_doc, new_all, age_hours
    return False, "fresh", new_doc, new_all, age_hours


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "profiles" / "profiles.sqlite"))
    ap.add_argument("--index-dir", default=str(ROOT / "data" / "processed" / "mse" / "index"))
    ap.add_argument("--half-life", type=float, default=30.0, help="兴趣半衰期（天）")
    ap.add_argument("--k", type=int, default=3, help="多兴趣中心数")
    ap.add_argument("--user-id", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--min-new-events", type=int, default=10,
                    help="新增 doc 事件达到该值时重建")
    ap.add_argument("--max-age-hours", type=float, default=24.0,
                    help="快照超过该年龄时重建")
    ap.add_argument("--force", action="store_true", help="忽略阈值，强制重建")
    ap.add_argument("--dry-run", action="store_true", help="只打印判断，不写快照")
    ap.add_argument("--no-bio", action="store_true", help="冷启动不使用 Bio")
    args = ap.parse_args()

    store = ProfileStore(args.db)
    users = [args.user_id] if args.user_id else (
        [u["user_id"] for u in store.list_users()] if args.all else []
    )
    if not users:
        ap.error("需要 --user-id 或 --all")

    index_dir = Path(args.index_dir)
    encoder = None if args.no_bio else _bio_encoder(index_dir)

    for uid in users:
        need, reason, new_doc, new_all, age = _decision(
            store, uid, args.min_new_events, args.max_age_hours, args.force
        )
        print(f"\n=== {uid} ===")
        print(f"need={need} reason={reason} new_doc={new_doc} new_all={new_all} "
              f"age={age:.2f}h")
        if not need:
            continue
        if args.dry_run:
            print("[dry-run] 跳过构建")
            continue

        store.upsert_user(uid)
        profile = build_dual(
            store, uid, index_dir,
            half_life_days=args.half_life, k=args.k, encoder=encoder,
        )
        save_dual(store, profile)
        block = profile.render()
        print(f"source={profile.interest.source} items={profile.interest.n_items} "
              f"events={profile.interest.n_events} "
              f"centroids={0 if profile.interest.centroids is None else len(profile.interest.centroids)} "
              f"profile_tokens={estimate_tokens(block)}")
        print(block)


if __name__ == "__main__":
    main()
