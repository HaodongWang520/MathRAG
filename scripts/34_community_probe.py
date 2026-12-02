"""步骤 34：社区画像探针（AUC / 社区级召回天花板 / 查询无概念比例）+ 条件重训。

A. 探针（test 2000 查询，候选来自现有 f24 缓存的 1500 池）
   4 维社区特征：
     c_cos    查询社区分布与文档社区分布的余弦
     c_top1   两者主社区是否一致（0/1）
     c_max    单社区最佳匹配 max_c q[c]*d[c]
     c_idf    按社区 IDF 加权的匹配 sum_c q[c]*d[c]*idf[c]
   以及：查询无概念比例、主社区分布、社区级召回天花板（top-k 社区限制下能覆盖多少金标）

B. 若某维 AUC >= 0.6：在 f24 上追加这些维，重训 GBDT（dev 2000），
   test 2000 配对 bootstrap 出 CI。

    python scripts/34_community_probe.py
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
from scipy import sparse as sp  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.retrieve import Retriever  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "community"
SEED = 42
DEV = CACHE / "dev_d4000_p1500_n0_rrf_bm25_minilm_f24.joblib"
TEST = CACHE / "test_d4000_p1500_n0_rrf_bm25_minilm_f24.joblib"
FEAT_NAMES = ["c_cos", "c_top1", "c_max", "c_idf"]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def offs(meta):
    o = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        o[i + 1] = o[i] + len(m["ids"])
    return o


def build_community_matrix():
    concept = joblib.load(PROC / "index" / "concept.pkl")
    M = concept["matrix"].tocsr().astype(np.float32)
    vocab = concept["vocab"]
    comm = json.load(open(PROC / "communities.json", encoding="utf-8"))
    nc = max(comm.values()) + 1
    P = sp.lil_matrix((len(vocab), nc), dtype=np.float32)
    for c, i in vocab.items():
        P[i, comm[c]] = 1.0
    C = (M @ P.tocsr()).toarray().astype(np.float32)
    nrm = np.linalg.norm(C, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    C = C / nrm
    sizes = {c: int((C[:, c] > 0).sum()) for c in range(nc)}
    idf = np.array([np.log(C.shape[0] / max(1, sizes[c])) for c in range(nc)], dtype=np.float32)
    return C, idf, comm, vocab, sizes, nc


def query_comm(qw, comm, nc):
    q = np.zeros(nc, dtype=np.float32)
    hit = 0
    for c, wv in qw.items():
        j = comm.get(c)
        if j is not None:
            q[j] += float(wv)
            hit += 1
    s = q.sum()
    return (q / s if s > 0 else q), hit


def feats_for(q, C, rows, idf):
    D = C[rows]
    f = np.zeros((len(rows), 4), dtype=np.float32)
    if q.sum() <= 0:
        return f
    qn = q / np.linalg.norm(q)
    cos = D @ qn
    f[:, 0] = cos
    f[:, 1] = (np.argmax(D, axis=1) == int(np.argmax(q))).astype(np.float32)
    prod = D * q[None, :]
    f[:, 2] = prod.max(axis=1)
    f[:, 3] = prod @ idf
    return f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    ret = Retriever(cfg)
    C, idf, comm, vocab, sizes, nc = build_community_matrix()
    log(f"社区矩阵 {C.shape}，社区规模 {sizes}")

    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])
    id2row = {d: i for i, d in enumerate(docs["doc_id"])}
    qdf = {}
    for split in ("dev", "test"):
        q = pd.read_parquet(PROC / f"queries_{split}.parquet", columns=["qid", "text", "tags"])
        qdf[split] = {r.qid: (r.text, [str(t) for t in r.tags] if r.tags is not None else [])
                      for r in q.itertuples(index=False)}

    # ---------- A. test 探针 ----------
    Xt, yt, mt = joblib.load(TEST)
    o = offs(mt)
    F = np.zeros((len(Xt), 4), dtype=np.float32)
    no_concept = 0
    qcomm_top = []
    cover = {1: [], 2: [], 3: []}
    allgold = {1: [], 2: [], 3: []}
    t0 = time.time()
    for i, m in enumerate(mt):
        s, e = int(o[i]), int(o[i + 1])
        text, tags = qdf["test"][m["qid"]]
        qw = ret.concept_weights(text, tags, expand=False)
        q, hit = query_comm(qw, comm, nc)
        if hit == 0 or q.sum() == 0:
            no_concept += 1
        else:
            qcomm_top.append(int(np.argmax(q)))
        rows = np.array([id2row.get(d, -1) for d in m["ids"]], dtype=np.int64)
        valid = rows >= 0
        if valid.any():
            idx = np.flatnonzero(valid)
            F[s + idx] = feats_for(q, C, rows[valid], idf)
        # 社区级召回天花板：只保留查询 top-k 社区内的文档
        pos = np.flatnonzero(yt[s:e] == 1)
        if len(pos) and q.sum() > 0:
            rows_g = np.array([id2row.get(m["ids"][j], -1) for j in pos])
            gr = C[rows_g]
            for k in (1, 2, 3):
                allowed = np.argsort(-q)[:k]
                reach = np.isin(np.argmax(gr, axis=1), allowed)
                allgold[k].append(float(reach.mean()))
        if i % 400 == 0:
            log(f"  probe {i}/{len(mt)} {time.time()-t0:.0f}s")

    log(f"查询无概念（或概念均不在图内）: {no_concept}/{len(mt)} = {no_concept/len(mt):.4f}")
    if qcomm_top:
        cnt = np.bincount(qcomm_top, minlength=nc)
        log(f"主社区分布 {dict(enumerate(cnt.tolist()))}")

    auc = {}
    for j, nm in enumerate(FEAT_NAMES):
        vals = []
        for i in range(len(mt)):
            s, e = int(o[i]), int(o[i + 1])
            yy = yt[s:e]
            if 0 < int(yy.sum()) < (e - s):
                vals.append(roc_auc_score(yy, F[s:e, j]))
        auc[nm] = round(float(np.mean(vals)), 4)
    log(f"AUC {auc}")

    # 与主导特征的相关性
    corr = {nm: round(float(np.corrcoef(F[:, j], Xt[:, 10])[0, 1]), 3)
            for j, nm in enumerate(FEAT_NAMES)}
    log(f"与 tag_jaccard 相关 {corr}")

    ceiling = {k: round(float(np.mean(v)), 4) for k, v in allgold.items()}
    log(f"社区级召回天花板（金标落点位于查询 top-k 社区内）: {ceiling}")

    np.save(OUT / "F_test_comm.npy", F)
    res = {"n": len(mt), "auc": auc, "corr_tag_jaccard": corr,
           "query_no_concept_ratio": round(no_concept / len(mt), 4),
           "community_recall_ceiling": ceiling, "community_sizes": sizes}

    # ---------- B. 条件重训 ----------
    if max(auc.values()) < 0.6:
        log("最大 AUC < 0.6，按门槛不进入重训")
    else:
        log("存在 AUC >= 0.6 的社区特征，进入重训")
        Xd, yd, md = joblib.load(DEV)
        od = offs(md)
        Fd = np.zeros((len(Xd), 4), dtype=np.float32)
        for i, m in enumerate(md):
            s, e = int(od[i]), int(od[i + 1])
            text, tags = qdf["dev"][m["qid"]]
            q, _ = query_comm(ret.concept_weights(text, tags, expand=False), comm, nc)
            rows = np.array([id2row.get(d, -1) for d in m["ids"]], dtype=np.int64)
            valid = rows >= 0
            if valid.any():
                idx = np.flatnonzero(valid)
                Fd[s + idx] = feats_for(q, C, rows[valid], idf)
            if i % 400 == 0:
                log(f"  dev feat {i}/{len(md)}")
        np.save(OUT / "F_dev_comm.npy", Fd)

        def train(X, y, meta, neg=300, wpos=300):
            rng = np.random.default_rng(SEED)
            oo = offs(meta)
            px, py, pw = [], [], []
            for i in range(len(meta)):
                s, e = int(oo[i]), int(oo[i + 1])
                yy = y[s:e]
                pos = np.flatnonzero(yy == 1)
                ngt = np.flatnonzero(yy == 0)
                if len(ngt) > neg:
                    ngt = rng.choice(ngt, neg, replace=False)
                keep = np.concatenate([pos, ngt])
                w = np.ones(len(keep), dtype=np.float32)
                w[:len(pos)] = float(wpos)
                px.append(X[s + keep]); py.append(yy[keep]); pw.append(w)
            m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06,
                                               random_state=SEED, early_stopping=False)
            m.fit(np.vstack(px), np.concatenate(py), sample_weight=np.concatenate(pw))
            return m

        def per_query(meta, scores):
            rows, s0 = [], 0
            for m in meta:
                n = len(m["ids"])
                order = np.argsort(-scores[s0:s0 + n])
                s0 += n
                g = set(m["gold"])
                r = metrics_for_query([m["ids"][i] for i in order], list(g),
                                      {d: 1.0 for d in g}, [10, 100])
                r["qid"] = m["qid"]
                rows.append(r)
            return rows

        m24 = train(Xd, yd, md)
        r24 = per_query(mt, m24.predict_proba(Xt)[:, 1])
        m28 = train(np.hstack([Xd, Fd]), yd, md)
        r28 = per_query(mt, m28.predict_proba(np.hstack([Xt, F]))[:, 1])
        agg = lambda r: {k: round(float(np.mean([x[k] for x in r])), 4)
                         for k in ("ndcg@10", "recall@10", "mrr@10")}
        d, lo, hi = paired_bootstrap([x["ndcg@10"] for x in r28], [x["ndcg@10"] for x in r24],
                                     n_boot=5000, seed=SEED)
        res["retrain"] = {"base24": agg(r24), "with_comm28": agg(r28),
                          "diff": round(float(d), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
        log(f"重训：base24 {agg(r24)['ndcg@10']:.4f} → +社区28 {agg(r28)['ndcg@10']:.4f} "
            f"({d:+.4f} [{lo:+.4f},{hi:+.4f}])")

    json.dump(res, open(OUT / "community_probe.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n== 社区画像探针 ==")
    for nm in FEAT_NAMES:
        print(f"  {nm:8s} AUC={auc[nm]:.4f}  与 tag_jaccard 相关 {corr[nm]:+.3f}")
    print(f"  查询无概念比例 = {res['query_no_concept_ratio']}")
    print(f"  社区级召回天花板 = {ceiling}")
    if "retrain" in res:
        r = res["retrain"]
        print(f"  重训 24→28 维：{r['base24']['ndcg@10']:.4f} → {r['with_comm28']['ndcg@10']:.4f} "
              f"({r['diff']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}])")


if __name__ == "__main__":
    main()
