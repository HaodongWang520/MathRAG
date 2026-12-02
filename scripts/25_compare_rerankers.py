"""步骤 25：三种重排器在同一候选集上的对照。

候选集与两个 GBDT 无关：取 RRF-1500 池里按 fused 分数排序的前 K 篇，
然后分别用 (a) 生产 pointwise GBDT、(b) LambdaMART、(c) BGE cross-encoder
对同一批 K 篇重排，比较 nDCG@10 / R@10 / MRR@10。

    python scripts/25_compare_rerankers.py --n 300 --k 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diagnosis_out" / "pylibs"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import lightgbm as lgb  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
PROC = ROOT / "data" / "processed" / "mse"
OUT = ROOT / "diagnosis_out" / "rerank_compare"
FUSED_COL = 7  # fused_score_norm
KS = [10]

GBDT_PARAMS = dict(max_iter=150, learning_rate=0.06, max_depth=None)
LM_PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
                 num_leaves=31, min_child_samples=40, feature_fraction=0.9,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                 lambdarank_truncation_level=20, num_threads=4, seed=42, verbose=-1)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def groups(meta, o):
    return [int(o[i + 1] - o[i]) for i in range(len(meta))]


def train_gbdt(X, y, meta, o, neg=300, seed=42):
    rng = np.random.default_rng(seed)
    parts_x, parts_y, parts_w = [], [], []
    for i in range(len(meta)):
        s, e = o[i], o[i + 1]
        yy = y[s:e]
        pos = np.flatnonzero(yy == 1)
        negi = np.flatnonzero(yy == 0)
        if neg and len(negi) > neg:
            negi = rng.choice(negi, neg, replace=False)
        keep = np.concatenate([pos, negi])
        w = np.ones(len(keep), dtype=np.float32)
        w[:len(pos)] = float(max(1, neg))
        parts_x.append(X[s + keep]); parts_y.append(yy[keep]); parts_w.append(w)
    Xt = np.vstack(parts_x); yt = np.concatenate(parts_y); wt = np.concatenate(parts_w)
    m = HistGradientBoostingClassifier(random_state=seed, early_stopping=False, **GBDT_PARAMS)
    m.fit(Xt, yt, sample_weight=wt)
    return m


def train_lambdamart(X, y, meta, o, neg=200, rounds=150, seed=42):
    rng = np.random.default_rng(seed)
    xs, ys, gs = [], [], []
    for i in range(len(meta)):
        s, e = o[i], o[i + 1]
        yy = y[s:e]
        pos = np.flatnonzero(yy == 1)
        negi = np.flatnonzero(yy == 0)
        if neg and len(negi) > neg:
            negi = rng.choice(negi, neg, replace=False)
        keep = np.concatenate([pos, negi])
        xs.append(X[s + keep]); ys.append(yy[keep]); gs.append(len(keep))
    p = dict(LM_PARAMS); p["seed"] = seed
    return lgb.train(p, lgb.Dataset(np.vstack(xs), label=np.concatenate(ys).astype(int), group=gs),
                     num_boost_round=rounds)


def load_bge(name="BAAI/bge-reranker-base"):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    return tok, model


def score_pairs(tok, model, pairs, batch=24, max_length=384):
    scores = []
    with torch.inference_mode():
        for st in range(0, len(pairs), batch):
            chunk = pairs[st:st + batch]
            enc = tok([p[0] for p in chunk], [p[1] for p in chunk], padding=True,
                      truncation=True, max_length=max_length, return_tensors="pt")
            out = model(**enc).logits.view(-1).float().numpy()
            scores.append(out)
            if (st // batch) % 20 == 0:
                log(f"  BGE {st}/{len(pairs)}")
    return np.concatenate(scores)


def evaluate(order_lists, meta, cand_ids):
    rows = []
    for i, m in enumerate(meta):
        g = set(m["gold"])
        ranked = [cand_ids[i][j] for j in order_lists[i]]
        r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, KS)
        r["qid"] = m["qid"]
        rows.append(r)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
    return agg, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--bge", default="BAAI/bge-reranker-base")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)

    Xd, yd, md = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf.joblib")
    Xt, yt, mt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf.joblib")
    mt = mt[: args.n]
    Xt = Xt[: int(offs(meta=mt)[-1])]
    od, ot = offs(md), offs(mt)

    log("训练 pointwise GBDT（生产配置）")
    g = train_gbdt(Xd, yd, md, od)
    log("训练 LambdaMART")
    lm = train_lambdamart(Xd, yd, md, od)

    # 候选集：按 fused 分数取前 K（与两个模型无关）
    cand_ids, cand_rows, first_stage = [], [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        order = np.argsort(-Xt[s:e, FUSED_COL])[: args.k]
        cand_rows.append(s + order)
        cand_ids.append([m["ids"][j] for j in order])
    ceiling = float(np.mean([1.0 if set(m["gold"]) & set(c) else 0.0 for m, c in zip(mt, cand_ids)]))
    log(f"候选 K={args.k} 的召回上限 = {ceiling:.4f}")

    res, rows = {}, {}
    res["first_stage"] = evaluate([list(range(args.k)) for _ in mt], mt, cand_ids)[0]

    for name, model in (("gbdt_pointwise", g), ("lambdamart", lm)):
        orders = []
        for i in range(len(mt)):
            Xc = Xt[cand_rows[i]]
            p = (model.predict_proba(Xc)[:, 1] if name == "gbdt_pointwise" else model.predict(Xc))
            orders.append(list(np.argsort(-p)))
        agg, r = evaluate(orders, mt, cand_ids)
        res[name] = agg
        rows[name] = r
        log(f"{name:16s} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f} MRR={agg['mrr@10']:.4f}")

    # BGE cross-encoder
    log(f"加载 {args.bge}")
    tok, bm = load_bge(args.bge)
    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
    dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
             for d, t, x in zip(docs["doc_id"], docs["title"], docs["text"])}
    qtext = {}
    for split in ("dev", "test"):
        q = pd.read_parquet(PROC / f"queries_{split}.parquet", columns=["qid", "text"])
        qtext.update(dict(zip(q["qid"], q["text"]) ))

    pairs, slices = [], []
    for i, m in enumerate(mt):
        qs = qtext[m["qid"]]
        for d in cand_ids[i]:
            pairs.append((qs, dtext.get(d, "")))
        slices.append(len(cand_ids[i]))
    t0 = time.time()
    sc = score_pairs(tok, bm, pairs)
    log(f"BGE 打分完成 {len(pairs)} 对，耗时 {time.time()-t0:.0f}s")
    st = 0
    orders = []
    for n_i in slices:
        orders.append(list(np.argsort(-sc[st:st + n_i])))
        st += n_i
    agg, r = evaluate(orders, mt, cand_ids)
    res["bge_reranker"] = agg
    rows["bge_reranker"] = r
    log(f"{'bge_reranker':16s} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f} MRR={agg['mrr@10']:.4f}")

    # 级联：GBDT 前 10 再交给 BGE 重排（只在这 10 篇内比较）
    top = 10
    pairs2, slices2, head_ids = [], [], []
    for i, m in enumerate(mt):
        Xc = Xt[cand_rows[i]]
        p = g.predict_proba(Xc)[:, 1]
        head = list(np.argsort(-p)[:top])
        hid = [cand_ids[i][j] for j in head]
        head_ids.append(hid)
        for d in hid:
            pairs2.append((qtext[m["qid"]], dtext.get(d, "")))
        slices2.append(len(hid))
    sc2 = score_pairs(tok, bm, pairs2)
    st, orders2 = 0, []
    for n_i in slices2:
        orders2.append(list(np.argsort(-sc2[st:st + n_i])))
        st += n_i
    agg, r = evaluate(orders2, mt, head_ids)
    res["gbdt_top10_then_bge"] = agg
    rows["gbdt_top10_then_bge"] = r
    log(f"{'gbdt+bge cascade':16s} nDCG@10={agg['ndcg@10']:.4f} MRR={agg['mrr@10']:.4f}")

    diffs = {}
    base = {r["qid"]: r for r in rows["gbdt_pointwise"]}
    for name, rws in rows.items():
        if name == "gbdt_pointwise":
            continue
        cur = {r["qid"]: r for r in rws}
        ids = sorted(set(base) & set(cur))
        d, lo, hi = paired_bootstrap([cur[q]["ndcg@10"] for q in ids],
                                     [base[q]["ndcg@10"] for q in ids], n_boot=2000, seed=42)
        diffs[name] = {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}

    out = {"n_queries": args.n, "k": args.k, "ceiling_recall": ceiling,
           "results": res, "diff_vs_gbdt": diffs, "bge_model": args.bge}
    json.dump(out, open(OUT / f"summary_n{args.n}_k{args.k}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n== 汇总（同一 {}-候选集）==".format(args.k))
    print(f"{'reranker':20s} {'nDCG@10':>8s} {'R@10':>7s} {'MRR@10':>7s}  vs GBDT")
    for k, v in res.items():
        s = (f"  {diffs[k]['diff']:+.4f} [{diffs[k]['lo']:+.4f},{diffs[k]['hi']:+.4f}]"
             if k in diffs else "")
        print(f"{k:20s} {v['ndcg@10']:8.4f} {v['recall@10']:7.4f} {v['mrr@10']:7.4f}{s}")


if __name__ == "__main__":
    main()
