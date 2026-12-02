"""步骤 60：把用户画像（兴趣质心）注入 GBDT 重排特征，看排序是否变好。

设计（避免“拿当前查询自己的金标当画像”）：
- 合成用户由 `47_make_user_data.py` 的同一套规则生成，但按 split 分别生成；
- 每条查询的画像只用**该用户时间上更早**的事件（指数半衰期 T=30 天）；
- 只在“有画像覆盖”的查询子集上训练与评估（其余查询画像为冷启动，特征全 0，会稀释结论）。

特征（每条 (query, doc) 行）：
  p_cos       候选文档向量与兴趣质心的余弦
  p_rank_inv  该池内按 p_cos 的 1/名次
  p_tag       文档标签与用户历史标签权重的加权重合（0..1）
  p_seen      文档是否出现在该用户更早的交互里（0/1）
  p_cos_rel   p_cos − 本查询池内的均值（相对度）

    python scripts/60_profile_rerank.py --arms both
输出 diagnosis_out/pool_ablation/profile_rerank.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
MINILM = ROOT / "diagnosis_out" / "minilm"
GCOLS = [0, 1, 3]
T_HALF = 30.0
K_USERS = 60


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def load_cache(split: str):
    X, y, meta, G = joblib.load(CACHE / f"nw_{split}_f26_minilm_g.joblib")
    return np.hstack([X, G[:, GCOLS]]).astype(np.float32), y, meta


def make_users(split: str, seed: int = 42) -> dict[str, list[tuple[str, str, float]]]:
    """按 47 号规则生成合成用户：返回 user_id -> [(qid, gold_doc, ts_days)]。"""
    rng = random.Random(seed)
    q = pd.read_parquet(PROC / f"queries_{split}.parquet")
    q["tags"] = q["tags"].apply(lambda x: [str(t) for t in list(x)])
    tag_counts = Counter(t for tags in q["tags"] for t in tags)
    top_tags = [t for t, c in tag_counts.most_common(50) if c >= 8]
    by_tag: dict[str, list[dict]] = {t: [] for t in top_tags}
    for row in q.itertuples(index=False):
        gold = row.gold
        gold = (gold.tolist()[0] if hasattr(gold, "tolist") else gold[0]) if len(gold) else None
        for t in row.tags:
            if t in by_tag and gold:
                by_tag[t].append({"qid": row.qid, "gold": str(gold)})

    users: dict[str, list[tuple[str, str, float]]] = {}
    used: set[str] = set()
    n_drift = int(round(K_USERS * 0.5))
    for i in range(K_USERS):
        drift = i < n_drift
        tag_a = top_tags[i % len(top_tags)]
        tag_b = top_tags[(i * 7 + 11) % len(top_tags)] if drift else None
        if drift and tag_b == tag_a:
            tag_b = top_tags[(top_tags.index(tag_a) + 5) % len(top_tags)]
        n = rng.randint(8, 18)
        n_a = int(round(n * (0.6 if drift else 1.0)))
        n_b = n - n_a
        pool_a = [x for x in by_tag.get(tag_a, []) if x["qid"] not in used]
        pool_b = [x for x in by_tag.get(tag_b, []) if x["qid"] not in used] if drift else []
        if len(pool_a) < n_a:
            pool_a = by_tag.get(tag_a, [])
        if drift and len(pool_b) < n_b:
            pool_b = by_tag.get(tag_b, [])
        picked_a = rng.sample(pool_a, min(n_a, len(pool_a))) if pool_a else []
        picked_b = rng.sample(pool_b, min(n_b, len(pool_b))) if pool_b else []
        picked = picked_a + picked_b
        if len(picked) < 8:
            continue
        t = rng.randint(0, 20)
        uid = f"u{i + 1:04d}"
        evs = []
        for j, item in enumerate(picked):
            evs.append((item["qid"], item["gold"], float(t)))
            used.add(item["qid"])
            if j < len(picked) - 1:
                t += rng.uniform(1, 7)
        users[uid] = evs
    return users


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="both")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("c26", str(ROOT / "scripts" / "26_cascade_k_sweep.py"))
    c26 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c26)

    doc_ids = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])["doc_id"].tolist()
    id2row = {d: i for i, d in enumerate(doc_ids)}
    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "tags"])
    doc_tags = {d: set(t.tolist() if hasattr(t, "tolist") else t)
                for d, t in zip(docs["doc_id"], docs["tags"])}
    E = np.load(MINILM / "docs_300000.npy", mmap_mode="r")
    log(f"文档 {len(doc_ids)}，向量 {E.shape}")

    Xd, yd, md = load_cache("dev")
    Xt, yt, mt = load_cache("test")
    od, ot = offs(md), offs(mt)

    res = {"t_half": T_HALF, "users": K_USERS, "features": ["p_cos", "p_rank_inv", "p_tag", "p_seen", "p_cos_rel"]}
    feats = {}
    covered = {}
    for split, X, meta, o in (("dev", Xd, md, od), ("test", Xt, mt, ot)):
        users = make_users(split)
        qid2row = {m["qid"]: i for i, m in enumerate(meta)}
        F = np.zeros((len(X), 5), dtype=np.float32)
        cov = []
        n_profiled = 0
        for uid, evs in users.items():
            for j, (qid, gold, ts) in enumerate(evs):
                i = qid2row.get(qid)
                if i is None or j == 0:
                    continue
                past = evs[:j]
                w = np.array([2.0 ** (-(ts - t2) / T_HALF) for _, _, t2 in past], dtype=np.float32)
                rows = [id2row[d] for _, d, _ in past if d in id2row]
                if not rows:
                    continue
                V = np.asarray(E[rows], dtype=np.float32)
                mu = (V * w[:, None]).sum(0)
                mu /= (np.linalg.norm(mu) + 1e-12)
                tagw: Counter = Counter()
                for (_, d, _), wi in zip(past, w):
                    for t in doc_tags.get(d, ()):
                        tagw[t] += float(wi)
                tw_sum = max(1e-9, sum(tagw.values()))
                seen = {d for _, d, _ in past}

                s, e = int(o[i]), int(o[i + 1])
                ids = meta[i]["ids"]
                prows = np.array([id2row.get(d, -1) for d in ids], dtype=np.int64)
                valid = prows >= 0
                sims = np.zeros(len(ids), dtype=np.float32)
                if valid.sum():
                    sims[valid] = np.asarray(E[prows[valid]], dtype=np.float32) @ mu
                f_cos = sims
                order = np.argsort(-f_cos)
                rank = np.empty(len(ids), dtype=np.float32)
                rank[order] = np.arange(1, len(ids) + 1)
                f_rank = 1.0 / rank
                f_tag = np.zeros(len(ids), dtype=np.float32)
                for k, d in enumerate(ids):
                    inter = doc_tags.get(d, set()) & set(tagw)
                    if inter:
                        f_tag[k] = sum(tagw[t] for t in inter) / tw_sum
                f_seen = np.array([1.0 if d in seen else 0.0 for d in ids], dtype=np.float32)
                f_rel = f_cos - float(f_cos.mean())
                F[s:e] = np.stack([f_cos, f_rank, f_tag, f_seen, f_rel], axis=1)
                cov.append(i)
                n_profiled += 1
        feats[split] = F
        covered[split] = np.array(sorted(set(cov)), dtype=np.int64)
        res[f"covered_{split}"] = int(len(covered[split]))
        log(f"{split}: 有画像覆盖的查询 {len(covered[split])} / {len(meta)}，画像行 {n_profiled}")

    # 覆盖子集上的配对比较：29 维 vs 29+5 维
    keep_d = np.concatenate([np.arange(od[i], od[i + 1]) for i in covered["dev"]])
    keep_t = np.concatenate([np.arange(ot[i], ot[i + 1]) for i in covered["test"]])
    Xd_c, yd_c, md_c = Xd[keep_d], yd[keep_d], [md[i] for i in covered["dev"]]
    Xt_c, yt_c, mt_c = Xt[keep_t], yt[keep_t], [mt[i] for i in covered["test"]]
    Fd_c, Ft_c = feats["dev"][keep_d], feats["test"][keep_t]
    od_c, ot_c = offs(md_c), offs(mt_c)

    def run_arm(name, Xa, Xb):
        g = c26.train_gbdt(Xa, yd_c, md_c, od_c)
        gs = g.predict_proba(Xb)[:, 1]
        vals = []
        for i, m in enumerate(mt_c):
            s, e = int(ot_c[i]), int(ot_c[i + 1])
            gold = set(m["gold"])
            order = np.argsort(-gs[s:e])
            ids = [m["ids"][j] for j in order]
            r = metrics_for_query(ids, list(gold), {d: 1.0 for d in gold}, [10])
            vals.append(r["ndcg@10"])
        v = np.array(vals)
        log(f"{name:22s} nDCG@10={v.mean():.4f}")
        return v

    base = run_arm("base29(covered)", Xd_c, Xt_c)
    prof = run_arm("base29+profile5", np.hstack([Xd_c, Fd_c]), np.hstack([Xt_c, Ft_c]))
    diff, lo, hi = paired_bootstrap(prof.tolist(), base.tolist(), n_boot=2000, seed=42)
    res["covered_subset"] = {"n_queries": int(len(mt_c)), "base29": float(base.mean()),
                             "profile_added": float(prof.mean()),
                             "diff": round(float(diff), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
                             "sig": bool(lo > 0 or hi < 0)}
    log(f"Δ = {diff:+.4f} [{lo:+.4f},{hi:+.4f}]  n={len(mt_c)}")

    # 逐特征单独加，定位负增益来源（共线 vs 无信号）
    singles = {}
    for j, nm in enumerate(["p_cos", "p_rank_inv", "p_tag", "p_seen", "p_cos_rel"]):
        v = run_arm(f"base29+{nm}", np.hstack([Xd_c, Fd_c[:, [j]]]), np.hstack([Xt_c, Ft_c[:, [j]]]))
        d1, l1, h1 = paired_bootstrap(v.tolist(), base.tolist(), n_boot=2000, seed=42)
        singles[nm] = {"ndcg": round(float(v.mean()), 4), "diff": round(float(d1), 4),
                       "ci": [round(float(l1), 4), round(float(h1), 4)], "sig": bool(l1 > 0 or h1 < 0)}
        log(f"  +{nm:10s} {v.mean():.4f}  Δ={d1:+.4f} [{l1:+.4f},{h1:+.4f}]")
    res["singles"] = singles

    # 单特征区分力（覆盖子集，逐查询 AUC 取均值）
    auc = {}
    names = ["p_cos", "p_rank_inv", "p_tag", "p_seen", "p_cos_rel"]
    for j, nm in enumerate(names):
        vals = []
        for i in range(len(mt_c)):
            s, e = int(ot_c[i]), int(ot_c[i + 1])
            yy = yt_c[s:e]
            if 0 < int(yy.sum()) < (e - s):
                vals.append(roc_auc_score(yy, Ft_c[s:e, j]))
        auc[nm] = round(float(np.mean(vals)), 4)
    res["feature_auc"] = auc
    log(f"单特征 AUC {auc}")

    json.dump(res, open(OUT / "profile_rerank.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"已写 {OUT / 'profile_rerank.json'}")


if __name__ == "__main__":
    main()
