"""步骤 49：检验时序兴趣画像到底有没有用（合成用户上的留出评估）。

对每个用户，把最后 20% 交互留出为“未来”，只用更早的交互建画像，然后看：
- cos_next：画像与下一次交互文档的余弦（越高质量越好）；
- cos_future：画像与未来文档质心的余弦；
- drift_gap：漂移用户上 cos(μ, 未来质心) − cos(μ, 过去质心)，越大说明越跟得上漂移。

对照：最后一次交互、无衰减质心、Bio 冷启动、全局质心、多兴趣注意力。
半衰期扫 7 / 30 / 90 / 180 / 不衰减。

    python scripts/49_eval_temporal_profile.py --k 3
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from mathrag.interactions import InteractionStore  # noqa: E402
from mathrag.user_profile import attention_similarity, build_interest  # noqa: E402
from mathrag.user_store import Event  # noqa: E402
from mathrag.vectors import DocVectors, encode_texts  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
INDEX = PROC / "index"
OUT = ROOT / "diagnosis_out" / "profile_eval"
HALF_LIVES = [7.0, 30.0, 90.0, 180.0, None]


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))


def as_events(uid: str, events, docs: DocVectors) -> tuple[list[Event], dict[str, np.ndarray]]:
    """把交互日志转换成兴趣构建器要的 Event + 文档向量。"""
    evs, vecs = [], {}
    for e in events:
        evs.append(Event(uid, e.item_id, "doc", "click", e.ts.isoformat(),
                         weight=e.weight, meta={}))
        v = docs.get(e.item_id)
        if v is not None:
            vecs[e.item_id] = v
    return evs, vecs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interactions", default=str(PROC / "user_interactions.jsonl"))
    ap.add_argument("--meta", default=str(PROC / "user_meta.json"))
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-past", type=int, default=5)
    ap.add_argument("--min-future", type=int, default=2)
    args = ap.parse_args()

    groups = InteractionStore(args.interactions).by_user()
    metas = {m["user_id"]: m for m in json.loads(Path(args.meta).read_text(encoding="utf-8"))}
    docs = DocVectors(INDEX / "dense_minilm.npy", INDEX / "dense_minilm_ids.json")
    bio_users = [u for u in groups if u in metas and metas[u].get("bio")]
    bios = {}
    if bio_users:
        bio_mat = encode_texts([metas[u]["bio"] for u in bio_users])
        bios = {u: bio_mat[i] for i, u in enumerate(bio_users)}

    cases = []
    all_past_vecs = []
    for uid, events in groups.items():
        n_future = max(args.min_future, int(round(len(events) * 0.2)))
        past, future = events[:-n_future], events[-n_future:]
        if len(past) < args.min_past:
            continue
        pv = [docs.get(e.item_id) for e in past]
        fv = [docs.get(e.item_id) for e in future]
        pv = [v for v in pv if v is not None]
        fv = [v for v in fv if v is not None]
        if len(pv) < args.min_past or len(fv) < 1:
            continue
        past_mat = np.stack([v / (np.linalg.norm(v) + 1e-12) for v in pv])
        future_mat = np.stack([v / (np.linalg.norm(v) + 1e-12) for v in fv])
        past_centroid = past_mat.mean(0)
        past_centroid /= np.linalg.norm(past_centroid) + 1e-12
        future_centroid = future_mat.mean(0)
        future_centroid /= np.linalg.norm(future_centroid) + 1e-12
        cases.append({
            "uid": uid,
            "past": past,
            "future": future,
            "past_mat": past_mat,
            "future_mat": future_mat,
            "past_centroid": past_centroid,
            "future_centroid": future_centroid,
            "t0": future[0].ts - timedelta(seconds=1),
            "drift": bool(metas.get(uid, {}).get("drift", False)),
            "bio": bios.get(uid),
        })
        all_past_vecs.append(past_mat)

    global_centroid = np.concatenate(all_past_vecs, axis=0).mean(0)
    global_centroid /= np.linalg.norm(global_centroid) + 1e-12

    rows = []
    per_user = []

    def add_row(name: str, cos_next: float, cos_future: float, drift_gap: float) -> None:
        rows.append({"method": name, "cos_next": cos_next,
                     "cos_future": cos_future, "drift_gap": drift_gap})

    # 基线：最后一次交互、无衰减、Bio、全局
    for name, picker in [
        ("last_event", lambda c: c["past_mat"][-1]),
        ("uniform_centroid", lambda c: c["past_centroid"]),
        ("global_centroid", lambda c: global_centroid),
    ]:
        nx, fw, gaps = [], [], []
        for c in cases:
            v = picker(c)
            nx.append(cos(v, c["future_mat"][0]))
            fw.append(cos(v, c["future_centroid"]))
            if c["drift"]:
                gaps.append(fw[-1] - cos(v, c["past_centroid"]))
        add_row(name, float(np.mean(nx)), float(np.mean(fw)), float(np.mean(gaps)) if gaps else 0.0)

    bio_nx, bio_fw, bio_gaps = [], [], []
    for c in cases:
        v = c["bio"]
        if v is None:
            continue
        bio_nx.append(cos(v, c["future_mat"][0]))
        bio_fw.append(cos(v, c["future_centroid"]))
        if c["drift"]:
            bio_gaps.append(bio_fw[-1] - cos(v, c["past_centroid"]))
    add_row("bio_cold_start", float(np.mean(bio_nx)) if bio_nx else 0.0,
            float(np.mean(bio_fw)) if bio_fw else 0.0,
            float(np.mean(bio_gaps)) if bio_gaps else 0.0)

    for T in HALF_LIVES:
        nx, fw, gaps = [], [], []
        for c in cases:
            evs, vecs = as_events(c["uid"], c["past"], docs)
            p = build_interest(
                c["uid"], evs, vecs, half_life_days=T, now=c["t0"],
                k=args.k, item_weight_cap=None,
            )
            mu = p.vector
            nx.append(cos(mu, c["future_mat"][0]))
            fw.append(cos(mu, c["future_centroid"]))
            if c["drift"]:
                gaps.append(fw[-1] - cos(mu, c["past_centroid"]))
        add_row(f"decay_T{int(T) if T else 'inf'}", float(np.mean(nx)),
                float(np.mean(fw)), float(np.mean(gaps)) if gaps else 0.0)

    # 多兴趣注意力（用下一文档向量当“查询代理”）
    nx = []
    for c in cases:
        evs, vecs = as_events(c["uid"], c["past"], docs)
        p = build_interest(
            c["uid"], evs, vecs, half_life_days=90.0, now=c["t0"],
            k=args.k, item_weight_cap=None,
        )
        if p.centroids is not None and p.centroid_weights is not None:
            cents, ws = p.centroids, p.centroid_weights
        else:
            cents, ws = np.stack([p.vector]), np.array([1.0])
        nx.append(attention_similarity(c["future_mat"][0], cents, ws))
    add_row(f"multi_k{args.k}_attn_T90", float(np.mean(nx)), float("nan"), float("nan"))

    print(f"cases={len(cases)} (drift={sum(c['drift'] for c in cases)}), k={args.k}, 半衰期扫描 {HALF_LIVES}")
    print(f"\n{'method':22} {'cos_next':>9} {'cos_future':>11} {'drift_gap':>10}")
    for r in rows:
        fw = "   nan" if np.isnan(r["cos_future"]) else f"{r['cos_future']:.4f}"
        print(f"{r['method']:22} {r['cos_next']:9.4f} {fw:>11} {r['drift_gap']:10.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    result = {"n_cases": len(cases), "k": args.k, "half_lives": HALF_LIVES, "rows": rows}
    (OUT / "temporal_profile_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\n已写 {OUT / 'temporal_profile_eval.json'}")


if __name__ == "__main__":
    main()
