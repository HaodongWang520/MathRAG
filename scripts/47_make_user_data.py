"""步骤 47：为 MSE 查询构造 user_id + 交互时间戳（合成用户，供画像实验）。

MSE 原始数据没有 user_id / 时间戳，所以这里显式造一份“可复现的合成交互日志”，
只用于验证时序画像机制，不代表真实用户：

- 稳定用户：全部交互围绕一个主题 tag；
- 漂移用户：前 60% 交互主题 A，后 40% 主题 B（用来检验半衰期是否真的跟得上兴趣漂移）；
- 时间：2026-06-01 起，间隔 1–7 天，整体落在 180 天内；
- 事件：ask（提问），item_id 用该查询的金标文档（代理“用户实际看过的文档”）；
- 同时生成 Bio（冷启动用）与教学画像种子（阶段/深度/薄弱/错误模式）。

    python scripts/47_make_user_data.py --users 60 --drift-ratio 0.5
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from mathrag.interactions import Interaction, InteractionStore  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
DEFAULT_OUT = PROC / "user_interactions.jsonl"
DEFAULT_META = PROC / "user_meta.json"

ERROR_LIBRARY = ["符号错误", "忽略定义域", "移项不变号", "积分常数遗漏", "条件漏检"]
STYLE_LIBRARY = [["例子优先", "分步推导"], ["先定义后例子"], ["公式优先"]]
STAGES = ["undergrad_low", "undergrad_high", "master"]
LEVELS = ["L1", "L2", "L2", "L3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=60)
    ap.add_argument("--drift-ratio", type=float, default=0.5, help="漂移用户比例")
    ap.add_argument("--min-events", type=int, default=8)
    ap.add_argument("--max-events", type=int, default=18)
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--meta", default=str(DEFAULT_META))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    q = pd.read_parquet(PROC / "queries_test.parquet")
    q["tags"] = q["tags"].apply(lambda x: [str(t) for t in list(x)])
    tag_counts = Counter(t for tags in q["tags"] for t in tags)
    top_tags = [t for t, c in tag_counts.most_common(50) if c >= args.min_events]

    by_tag: dict[str, list[dict]] = {t: [] for t in top_tags}
    for row in q.itertuples(index=False):
        for t in row.tags:
            if t in by_tag:
                by_tag[t].append({"qid": row.qid, "gold": str(row.gold[0]), "text": row.text})

    users, metas = [], []
    used_qids: set[str] = set()
    n_drift = int(round(args.users * args.drift_ratio))

    for i in range(args.users):
        drift = i < n_drift
        tag_a = top_tags[i % len(top_tags)]
        tag_b = top_tags[(i * 7 + 11) % len(top_tags)] if drift else None
        if drift and tag_b == tag_a:
            tag_b = top_tags[(top_tags.index(tag_a) + 5) % len(top_tags)]

        n = rng.randint(args.min_events, args.max_events)
        n_a = int(round(n * (0.6 if drift else 1.0)))
        n_b = n - n_a

        pool_a = [x for x in by_tag.get(tag_a, []) if x["qid"] not in used_qids]
        pool_b = [x for x in by_tag.get(tag_b, []) if x["qid"] not in used_qids] if drift else []
        if len(pool_a) < n_a:
            pool_a = by_tag.get(tag_a, [])  # 不够就允许复用，保证每个用户有足够事件
        if drift and len(pool_b) < n_b:
            pool_b = by_tag.get(tag_b, [])

        picked_a = rng.sample(pool_a, min(n_a, len(pool_a))) if pool_a else []
        picked_b = rng.sample(pool_b, min(n_b, len(pool_b))) if pool_b else []
        picked = picked_a + picked_b
        if len(picked) < args.min_events:
            print(f"[skip] {i}: 主题 {tag_a}/{tag_b} 事件不足 ({len(picked)})")
            continue

        start = datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(days=rng.randint(0, 20))
        span = max(args.days // 2, 30)
        ts = start
        uid = f"u{i + 1:04d}"
        for j, item in enumerate(picked):
            phase = "A" if j < len(picked_a) else "B"
            users.append(
                Interaction(
                    user_id=uid, item_id=item["gold"], ts=ts, event="ask",
                    weight=1.0, qid=item["qid"],
                )
            )
            used_qids.add(item["qid"])
            gap = rng.uniform(1, 7) if j < len(picked) - 1 else 0
            ts = ts + timedelta(days=gap)

        stage = STAGES[i % len(STAGES)]
        level = LEVELS[i % len(LEVELS)]
        weak = [tag_b] if drift else [top_tags[(i * 3 + 2) % len(top_tags)]]
        bio = (
            f"I am a {stage.replace('_', ' ')} student studying {tag_a}."
            + (f" Recently I have been reading about {tag_b}." if drift else "")
        )
        metas.append({
            "user_id": uid,
            "bio": bio,
            "stage": stage,
            "goal": ["exam", "homework", "research", "interest"][i % 4],
            "level": level,
            "language": "中文",
            "styles": STYLE_LIBRARY[i % len(STYLE_LIBRARY)],
            "weak": weak,
            "error_patterns": [ERROR_LIBRARY[i % len(ERROR_LIBRARY)]],
            "primary_tag": tag_a,
            "drift_tag": tag_b,
            "drift": bool(drift),
            "n_events": len(picked),
            "start": start.isoformat(),
            "end": ts.isoformat(),
        })

    # 重排：同一用户按时间
    users.sort(key=lambda e: (e.user_id, e.ts))
    store = InteractionStore(args.out)
    if Path(args.out).exists():
        Path(args.out).unlink()  # 合成数据每次重建，避免叠加
    store.append(users)
    Path(args.meta).write_text(json.dumps(metas, ensure_ascii=False, indent=1), encoding="utf-8")

    n_users = len({e.user_id for e in users})
    print(f"写入 {args.out}: {len(users)} 条交互 / {n_users} 用户")
    print(f"写入 {args.meta}: {len(metas)} 份 Bio + 教学画像种子")
    print(f"漂移用户 {sum(1 for m in metas if m['drift'])} / {len(metas)}；时间跨度 {args.days} 天内")
    for m in metas[:5]:
        print(f"  {m['user_id']}: n={m['n_events']}, {m['primary_tag']} -> {m['drift_tag']}, level={m['level']}")


if __name__ == "__main__":
    main()
