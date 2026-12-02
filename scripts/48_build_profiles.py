"""步骤 48：从事件表构建双画像并写回快照（离线，RAG 直接读 JSON）。

    python scripts/48_build_profiles.py --all --half-life 30 --k 3
    python scripts/48_build_profiles.py --user-id u_calc --half-life 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mathrag.minilm import MinilmIndex  # noqa: E402
from mathrag.user_profile import build_dual, save_dual  # noqa: E402
from mathrag.profile import estimate_tokens  # noqa: E402
from mathrag.user_store import ProfileStore  # noqa: E402


def _bio_encoder(index_dir: Path) -> MinilmIndex | None:
    """只为 Bio 编码：用一个 1×384 的空索引，避免把 300k 文档向量再读一遍。"""
    try:
        dim = int(np.load(index_dir / "dense_minilm.npy", mmap_mode="r").shape[1])
        return MinilmIndex(np.zeros((1, dim), dtype=np.float32), ["__bio__"])
    except Exception as exc:
        print(f"[warn] Bio 编码不可用：{exc}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "profiles" / "profiles.sqlite"))
    ap.add_argument("--index-dir", default=str(ROOT / "data" / "processed" / "mse" / "index"))
    ap.add_argument("--half-life", type=float, default=30.0, help="兴趣半衰期（天）")
    ap.add_argument("--k", type=int, default=3, help="多兴趣中心数")
    ap.add_argument("--user-id", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-bio", action="store_true", help="冷启动不使用 Bio")
    args = ap.parse_args()

    store = ProfileStore(args.db)
    users = [args.user_id] if args.user_id else ([u["user_id"] for u in store.list_users()] if args.all else [])
    if not users:
        ap.error("需要 --user-id 或 --all")

    index_dir = Path(args.index_dir)
    encoder = None if args.no_bio else _bio_encoder(index_dir)

    for uid in users:
        profile = build_dual(
            store, uid, index_dir, half_life_days=args.half_life, k=args.k, encoder=encoder
        )
        save_dual(store, profile)
        block = profile.render()
        print(f"\n=== {uid} ===")
        print(f"source={profile.interest.source} items={profile.interest.n_items} "
              f"events={profile.interest.n_events} centroids="
              f"{0 if profile.interest.centroids is None else len(profile.interest.centroids)} "
              f"profile_tokens={estimate_tokens(block)}")
        print(block)


if __name__ == "__main__":
    main()
