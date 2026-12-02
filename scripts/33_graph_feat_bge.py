"""步骤 33：不用 MiniLM 的"图"——概念图 meta-path 候选相似度特征 + 端到端 BGE。

图特征（doc–concept–doc 一步 meta-path，NPMI 加权概念图）：
  g_density   候选与最近 k 个概念图邻居的平均相似度
  g_consensus 这 k 个邻居的 fused_score_norm 均值（沿图传播一步）

粗排用生产配置 GBDT（与步骤 29 的 24 维口径一致），再对前 25 交 BGE 精排；
对照组 24 维 + BGE 的分数已在 diagnosis_out/cascade_sparse 缓存（K=25 → 0.7030）。

    python scripts/33_graph_feat_bge.py
"""
from __future__ import annotations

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
from scipy import sparse as sp  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402

ROOTP = ROOT
PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "graph_feat"
DEV = CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib"
TEST = CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib"
KNN = 10
SEED = 42
BGE = "BAAI/bge-reranker-base"
KMAX = 25
KS = [10, 15, 20, 25]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def npmi_adj(neighbors, df, n_docs, thresh=0.2, top_k=20, vocab=None):
    out = {}
    for a, lst in neighbors.items():
        pa = max(df.get(a, 1), 1) / n_docs
        keep = []
        for b, w in lst:
            pb = max(df.get(b, 1), 1) / n_docs
            pab = min(np.exp(w) * pa * pb, min(pa, pb))
            v = w / (-np.log(max(pab, 1e-12)))
            if v >= thresh:
                keep.append((b, float(v)))
        out[a] = sorted(keep, key=lambda x: -x[1])[:top_k]
    return out


def build_features(X, meta, M, id2row, W, vocab, n_words=500):
    o = offs(meta)
    G = np.zeros((len(X), 2), dtype=np.float32)
    t0 = time.time()
    for i, m in enumerate(meta):
        s, e = int(o[i]), int(o[i + 1])
        rows = np.array([id2row.get(d, -1) for d in m["ids"]], dtype=np.int64)
        valid = rows >= 0
        idx = np.flatnonzero(valid)
        if len(idx) > 3:
            A = M[rows[valid]]                        # (n,500) sparse
            A2 = np.asarray(A.dot(W)) + np.asarray(A.todense())   # meta-path 一步
            nrm = np.linalg.norm(A2, axis=1, keepdims=True)
            nrm[nrm == 0] = 1.0
            A2 /= nrm
            S = A2 @ A2.T
            np.fill_diagonal(S, -1.0)
            k = min(KNN, len(idx) - 1)
            nb = np.argpartition(-S, k, axis=1)[:, :k]
            vals = np.take_along_axis(S, nb, axis=1)
            f7 = X[s:s + e, 7][idx]
            G[s + idx, 0] = vals.mean(axis=1)
            G[s + idx, 1] = f7[nb].mean(axis=1)
        if i % 200 == 0:
            log(f"  feat {i}/{len(meta)} {time.time()-t0:.0f}s")
    return G


def per_query(meta, scores, cut=100):
    rows, start = [], 0
    for m in meta:
        n = len(m["ids"])
        order = np.argsort(-scores[start:start + n])
        start += n
        ranked = [m["ids"][i] for i in order]
        g = set(m["gold"])
        r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, [10, cut])
        r["qid"] = m["qid"]
        rows.append(r)
    return rows


def train_gbdt(X, y, meta, neg=300, wpos=300):
    rng = np.random.default_rng(SEED)
    o = offs(meta)
    px, py, pw = [], [], []
    for i in range(len(meta)):
        s, e = int(o[i]), int(o[i + 1])
        yy = y[s:e]
        pos = np.flatnonzero(yy == 1)
        ng = np.flatnonzero(yy == 0)
        if len(ng) > neg:
            ng = rng.choice(ng, neg, replace=False)
        keep = np.concatenate([pos, ng])
        w = np.ones(len(keep), dtype=np.float32)
        w[:len(pos)] = float(wpos)
        px.append(X[s + keep]); py.append(yy[keep]); pw.append(w)
    m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=SEED,
                                       early_stopping=False)
    m.fit(np.vstack(px), np.concatenate(py), sample_weight=np.concatenate(pw))
    return m


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)

    Xd, yd, md = joblib.load(DEV)
    Xt, yt, mt = joblib.load(TEST)
    mt = mt[:300]
    ot = offs(mt)
    Xt = Xt[: int(ot[-1])]
    log(f"dev {Xd.shape} / test300 {Xt.shape}")

    concept = joblib.load(PROC / "index" / "concept.pkl")
    M, vocab = concept["matrix"].tocsr(), concept["vocab"]
    df = {v: int((M[:, i] > 0).sum()) for v, i in vocab.items()}
    nb = json.load(open(PROC / "neighbors.json", encoding="utf-8"))
    nb_npmi = npmi_adj(nb, df, M.shape[0])
    W = np.zeros((len(vocab), len(vocab)), dtype=np.float32)
    for a, lst in nb_npmi.items():
        i = vocab.get(a)
        if i is None:
            continue
        for b, wv in lst:
            j = vocab.get(b)
            if j is None:
                continue
            W[i, j] = wv
            W[j, i] = wv
    rs = W.sum(axis=1, keepdims=True); rs[rs == 0] = 1.0
    W = (W / rs).astype(np.float32)
    log(f"NPMI 图边 {sum(len(v) for v in nb_npmi.values())}，W {W.shape}")

    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])
    id2row = {d: i for i, d in enumerate(docs["doc_id"])}

    # 图特征（dev 全量用于训练）
    Gp = OUT / "G_sparse_dev.npy"
    Gp_t = OUT / "G_sparse_test300.npy"
    if Gp.exists():
        Gd = np.load(Gp)
        log("复用 dev 图特征")
    else:
        Gd = build_features(Xd, md, M, id2row, W, vocab)
        np.save(Gp, Gd)
    if Gp_t.exists():
        Gt = np.load(Gp_t)
        log("复用 test 图特征")
    else:
        Gt = build_features(Xt, mt, M, id2row, W, vocab)
        np.save(Gp_t, Gt)

    # 单特征 AUC（test 300）
    auc, o = {}, offs(mt)
    for j, nm in ((0, "g_density"), (1, "g_consensus")):
        vals = []
        for i in range(len(mt)):
            s, e = int(o[i]), int(o[i + 1])
            yy = yt[s:e]
            if 0 < int(yy.sum()) < (e - s):
                vals.append(roc_auc_score(yy, Gt[s:e, j]))
        auc[nm] = round(float(np.mean(vals)), 4)
    log(f"图特征 AUC {auc}")

    res = {}
    rows_store = {}
    for name, Xd_v, Xt_v, dim in (("gbdt24", Xd, Xt, 24), ("gbdt26", np.hstack([Xd, Gd]), np.hstack([Xt, Gt]), 26)):
        m = train_gbdt(Xd_v, yd, md)
        sc = m.predict_proba(Xt_v)[:, 1]
        rows = per_query(mt, sc)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        ceil = {}
        start = 0
        for mm in mt:
            n = len(mm["ids"])
            order = np.argsort(-sc[start:start + n])[:KMAX]
            start += n
            ceil.setdefault("gold", 0)
            ceil["gold"] += 1.0 if set(mm["gold"]) & set(mm["ids"][i] for i in order) else 0.0
        ceil = round(ceil["gold"] / len(mt), 4)
        res[name] = {"metrics": agg, "ceiling@25": ceil}
        rows_store[name] = rows
        log(f"{name} nDCG@10={agg['ndcg@10']:.4f} ceiling@25={ceil:.4f}")
        np.save(OUT / f"gbdt_scores_{name}.npy", sc)

    d, lo, hi = paired_bootstrap([r["ndcg@10"] for r in rows_store["gbdt26"]],
                                 [r["ndcg@10"] for r in rows_store["gbdt24"]], n_boot=5000, seed=SEED)
    res["gbdt26_minus_24"] = {"diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
    log(f"Δ(26−24) = {d:+.4f} [{lo:+.4f},{hi:+.4f}]")

    # ---- BGE 精排（只对新增图特征这一组打一次分）----
    sc26 = np.load(OUT / "gbdt_scores_gbdt26.npy")
    topk_ids, topk_idx = [], []
    start = 0
    for mm in mt:
        n = len(mm["ids"])
        o = np.argsort(-sc26[start:start + n])[:KMAX]
        topk_ids.append([mm["ids"][i] for i in o])
        start += n
    cache = OUT / f"bge_top{KMAX}_n{len(mt)}_graph.npz"
    if cache.exists():
        z = np.load(cache); sc = z["scores"]; el = float(z["elapsed"]); log("复用 BGE 分数")
    else:
        docs_t = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
        dtext = {d: (str(t or "") + "\n" + str(x or ""))[:1500]
                 for d, t, x in zip(docs_t["doc_id"], docs_t["title"], docs_t["text"])}
        qtext = dict(zip(*[pd.read_parquet(PROC / "queries_test.parquet", columns=[c])[c]
                           for c in ("qid", "text")]))
        pairs = [(qtext[mm["qid"]], dtext.get(dd, "")) for i, mm in enumerate(mt) for dd in topk_ids[i]]
        log(f"BGE 打分 {len(pairs)} 对")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BGE)
        bm = AutoModelForSequenceClassification.from_pretrained(BGE).eval()
        t0 = time.time(); parts = []
        with torch.inference_mode():
            for st in range(0, len(pairs), 12):
                enc = tok([p[0] for p in pairs[st:st + 12]], [p[1] for p in pairs[st:st + 12]],
                          padding=True, truncation=True, max_length=384, return_tensors="pt")
                parts.append(bm(**enc).logits.view(-1).float().numpy())
                if (st // 12) % 40 == 0:
                    log(f"  {st}/{len(pairs)} {time.time()-t0:.0f}s")
        sc = np.concatenate(parts); el = time.time() - t0
        np.savez(cache, scores=sc, qids=np.array([mm["qid"] for mm in mt]), elapsed=el)
        log(f"BGE 完成 {el:.0f}s，{len(pairs)/el:.2f} 对/s")

    res["bge_throughput"] = round(len(sc) / el, 2) if el else None
    res["cascade"] = {}
    for K in KS:
        orders = [list(np.argsort(-sc[i * KMAX:i * KMAX + K])) for i in range(len(mt))]
        rows = []
        for i, mm in enumerate(mt):
            ranked = [topk_ids[i][j] for j in orders[i]]
            g = set(mm["gold"])
            r = metrics_for_query(ranked, list(g), {d: 1.0 for d in g}, [10])
            r["qid"] = mm["qid"]
            rows.append(r)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "mrr@10")}
        res["cascade"][str(K)] = agg
        log(f"cascade K={K} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f}")

    json.dump({"n": len(mt), "auc": auc, **res}, open(OUT / "graph_feat_bge.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n== 三路召回 + 概念图 meta-path 特征（无 MiniLM）==")
    print(f"{'variant':10s} {'nDCG@10':>8s} {'R@10':>7s} {'MRR@10':>7s} {'ceil@25':>8s}")
    for k in ("gbdt24", "gbdt26"):
        v = res[k]["metrics"]
        print(f"{k:10s} {v['ndcg@10']:8.4f} {v['recall@10']:7.4f} {v['mrr@10']:7.4f} {res[k]['ceiling@25']:8.4f}")
    print(f"Δ(26−24) = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print("\n端到端 BGE（粗排 GBDT26 前 25）:")
    for K in KS:
        a = res["cascade"][str(K)]
        print(f"  K={K:<3d} nDCG@10={a['ndcg@10']:.4f}  R@10={a['recall@10']:.4f}  MRR={a['mrr@10']:.4f}")


if __name__ == "__main__":
    main()
