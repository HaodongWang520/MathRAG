"""步骤 35：候选池两方案消融（社区 top-3 门控 vs RRF ∪ MiniLM top-1500），端到端走 BGE K25。

两臂只在「候选池怎么组」上不同，24 维特征与重排器完全一致：
  臂 A  comm   ：三路 RRF 候选按查询 top-3 社区过滤，再截断到 1500
  臂 B  minilm ：三路 RRF 候选 ∪ MiniLM top-1500（作为额外一路，权重 0.3，不计入 n_sources）
基线 base    ：现有 sparse 栈缓存（三路 RRF，无过滤、无额外路）

阶段：
  --stage probe  50 查询快检（池大小 / 池召回 / 与基线重叠）
  --stage feats  dev2000 + test2000 两臂 24 维特征
  --stage eval   GBDT 全池 + 300 查询锚点上的 BGE K25 级联 + 配对 bootstrap

    python scripts/35_pool_ablation.py --stage probe
"""
from __future__ import annotations

import argparse
import importlib.util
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

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.rerank import FEATURES, FeatureBuilder  # noqa: E402
from mathrag.retrieve import Retriever  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
CACHE = ROOT / "diagnosis_out" / "cache"
SEM = ROOT / "diagnosis_out" / "semantic"
MINILM = ROOT / "diagnosis_out" / "minilm"
OUT = ROOT / "diagnosis_out" / "pool_ablation"
ARMS = ("comm", "minilm")
KS = [10, 15, 20, 25]
TOPK_EXTRA = 1500
ANCHOR_N = 300
KMAX = 25


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# 社区门控所需数据
# --------------------------------------------------------------------------- #
def build_community():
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
    return C, comm, nc


def query_comm_weights(ret: Retriever, text: str, tags: list[str], comm: dict, nc: int) -> np.ndarray:
    q = np.zeros(nc, dtype=np.float32)
    for c, w in ret.concept_weights(text, tags).items():
        j = comm.get(c)
        if j is not None:
            q[j] += float(w)
    return q


def top_communities(qvec: np.ndarray, k: int = 3) -> list[int]:
    if qvec.sum() <= 0:
        return []
    order = np.argsort(-qvec)
    return [int(j) for j in order[:k] if qvec[j] > 0]


# --------------------------------------------------------------------------- #
# MiniLM top-K
# --------------------------------------------------------------------------- #
def minilm_tops(split: str, k: int = TOPK_EXTRA) -> tuple[list[str], np.ndarray]:
    cache = OUT / f"minilm_top{k}_{split}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["qids"].tolist(), z["rows"]
    z = np.load(SEM / f"qemb_{split}.npz")
    qids = z["qids"].tolist()
    Q = z["emb"].astype(np.float32)
    D = np.load(MINILM / "docs_300000.npy").astype(np.float32)
    out = np.zeros((len(qids), k), dtype=np.int32)
    step = 64
    t0 = time.time()
    for st in range(0, len(qids), step):
        qb = Q[st:st + step]                       # (b, 384)
        S = D @ qb.T                               # (300000, b)
        part = np.argpartition(-S, k, axis=0)[:k]  # (k, b)
        for j in range(part.shape[1]):
            idx = part[:, j]
            out[st + j] = idx[np.argsort(-S[idx, j])]
        if (st // step) % 5 == 0:
            log(f"  minilm {split} {st}/{len(qids)}  {time.time()-t0:.0f}s")
    np.savez(cache, qids=np.array(qids), rows=out)
    log(f"MiniLM top{k} {split} 完成：{time.time()-t0:.0f}s -> {cache.name}")
    del D
    import gc
    gc.collect()
    return qids, out


# --------------------------------------------------------------------------- #
# 按臂建特征
# --------------------------------------------------------------------------- #
def build_arm(split: str, arm: str, limit: int | None = None):
    cfg = Config.load(str(ROOT / "configs" / "default.yaml"), ROOT)
    ret = Retriever(cfg)
    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])
    doc_ids = docs["doc_id"].tolist()
    id2row = {d: i for i, d in enumerate(doc_ids)}

    C, comm, nc = build_community()
    mqids, mrows = minilm_tops(split) if arm == "minilm" else ([], None)
    midx = {q: i for i, q in enumerate(mqids)}

    builder = FeatureBuilder(cfg, ret, depth=4000, pool=1500)
    queries = pd.read_parquet(PROC / f"queries_{split}.parquet")
    if limit:
        queries = queries.head(limit)

    X_parts, y_parts, meta = [], [], []
    stats = {"pool_size": [], "no_concept": 0, "allowed_docs": []}
    t0 = time.time()
    for n, row in enumerate(queries.itertuples(index=False)):
        if arm == "comm":
            qv = query_comm_weights(ret, row.text, row.tags, comm, nc)
            topc = top_communities(qv, 3)
            if not topc:
                allowed = None
                stats["no_concept"] += 1
            else:
                allowed = np.zeros(C.shape[0], dtype=bool)
                for j in topc:
                    allowed |= C[:, j] > 0
                stats["allowed_docs"].append(int(allowed.sum()))
            builder.pool_extra_run = None
            if allowed is None:
                builder.pool_filter = None
            else:
                builder.pool_filter = lambda d, _a=allowed: bool(_a[id2row[d]])
        else:
            ids = [doc_ids[i] for i in mrows[midx[row.qid]]]
            builder.pool_filter = None
            builder.pool_extra_run = lambda text, tags, _ids=ids: [(d, 0.0) for d in _ids]

        X, y, pool, gold = builder.build(row)
        if len(pool) == 0:
            continue
        stats["pool_size"].append(len(pool))
        X_parts.append(X)
        y_parts.append(y)
        meta.append({"qid": row.qid, "ids": pool, "gold": gold})
        if n % 400 == 0:
            log(f"  {arm}/{split} {n}/{len(queries)}  {time.time()-t0:.0f}s")

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    in_pool = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in meta]))
    log(f"{arm}/{split}: {len(meta)} 查询 {X.shape} 池召回={in_pool:.4f} "
        f"池大小中位={int(np.median(stats['pool_size']))} 无概念={stats['no_concept']} "
        f"耗时 {time.time()-t0:.0f}s")
    if arm == "comm" and stats["allowed_docs"]:
        log(f"  允许文档数中位={int(np.median(stats['allowed_docs']))}")
    return X, y, meta, in_pool


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #
def train_eval(Xd, yd, md, Xt, yt, mt, c26):
    od = c26.offs(md)
    ot = c26.offs(mt)
    g = c26.train_gbdt(Xd, yd, md, od)
    gs = g.predict_proba(Xt)[:, 1]
    orders, ids_per_q = [], []
    for i, m in enumerate(mt):
        s, e = ot[i], ot[i + 1]
        o = np.argsort(-gs[s:e])[:KMAX]
        orders.append(o)
        ids_per_q.append([m["ids"][j] for j in o])
    agg, rows = c26.evaluate([list(range(KMAX)) for _ in mt], mt, ids_per_q)
    ceil = {K: float(np.mean([1.0 if set(m["gold"]) & set(c[:K]) else 0.0
                              for m, c in zip(mt, ids_per_q)])) for K in KS}
    return g, gs, rows, agg, ceil, ids_per_q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="probe", choices=["probe", "feats", "eval"])
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--arm", default="comm,minilm")
    ap.add_argument("--split", default="dev,test")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--bge", default="BAAI/bge-reranker-base")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    c26 = _load_mod("cascade26", ROOT / "scripts" / "26_cascade_k_sweep.py")

    if args.stage == "probe":
        Xb, yb, mb = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
        base = {m["qid"]: m for m in mb[: args.limit]}
        rec_base = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in base.values()]))
        log(f"base 50 查询池召回={rec_base:.4f}")
        res = {"base_pool_recall": rec_base}
        for arm in ARMS:
            X, y, meta, rec = build_arm("test", arm, limit=args.limit)
            overlap = np.mean([len(set(m["ids"]) & set(base[m["qid"]]["ids"])) / max(1, len(m["ids"]))
                               for m in meta if m["qid"] in base])
            log(f"{arm}: 池召回={rec:.4f} 与 base 池重叠={overlap:.3f}")
            res[arm] = {"pool_recall": rec, "overlap_with_base": float(overlap)}
        json.dump(res, open(OUT / "probe50.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return

    if args.stage == "feats":
        # 一个进程只建 (arm, split) 一个缓存：FeatureBuilder 自身常驻 1.5–2 GB，
        # 连做两个会在 vstack 时把内存顶爆（实测被系统杀掉）。
        arms = [a for a in args.arm.split(",") if a]
        splits = [s for s in args.split.split(",") if s]
        for arm in arms:
            for split in splits:
                X, y, meta, rec = build_arm(split, arm)
                p = CACHE / f"{split}_d4000_p1500_n0_rrf_bm25_sparse_f24_{arm}.joblib"
                joblib.dump((X, y, meta), p, compress=0)
                json.dump({"pool_recall": rec, "n": len(meta), "rows": len(y)},
                          open(OUT / f"{arm}_{split}_meta.json", "w", encoding="utf-8"),
                          ensure_ascii=False, indent=1)
                log(f"已写 {p.name}")
                del X, y, meta
        return

    # ---------------- eval ----------------
    Xbd, ybd, mbd = joblib.load(CACHE / "dev_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    Xbt, ybt, mbt = joblib.load(CACHE / "test_d4000_p1500_n0_rrf_bm25_sparse_f24.joblib")
    res = {}
    g, gs, rows_b, agg_b, ceil_b, _ = train_eval(Xbd, ybd, mbd, Xbt, ybt, mbt, c26)
    rec_bd = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in mbd]))
    rec_bt = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in mbt]))
    res["base"] = {"gbdt": agg_b, "ceiling": ceil_b, "n": len(mbt),
                   "pool_recall_dev": rec_bd, "pool_recall_test": rec_bt}
    log(f"base 池召回 dev={rec_bd:.4f} test={rec_bt:.4f}；GBDT 全池 nDCG@10={agg_b['ndcg@10']:.4f} "
        f"上限@25={ceil_b[25]:.4f}")

    # 基线 300 锚点的 BGE 分数（复用缓存）
    zb = np.load(ROOT / "diagnosis_out" / "cascade_sparse" / f"bge_top{KMAX}_n{ANCHOR_N}_sparse.npz",
                 allow_pickle=True)
    anchor_qids = zb["qids"].tolist()
    base_scores = zb["scores"]
    mb = {m["qid"]: m for m in mbt}
    otb = c26.offs(mbt)
    qt_b = {}
    q = pd.read_parquet(PROC / "queries_test.parquet", columns=["qid", "text"])
    qt_b.update(dict(zip(q["qid"], q["text"])))
    base_top = {}
    for i, m in enumerate(mbt):
        s, e = otb[i], otb[i + 1]
        o = np.argsort(-gs[s:e])[:KMAX]
        base_top[m["qid"]] = [m["ids"][j] for j in o]
    orders = [list(np.argsort(-base_scores[i * KMAX:(i + 1) * KMAX])) for i in range(len(anchor_qids))]
    agg, rows = c26.evaluate(orders, [mb[q] for q in anchor_qids], [base_top[q] for q in anchor_qids])
    res["base_bge_k25"] = agg
    log(f"base BGE K25 nDCG@10={agg['ndcg@10']:.4f}（应≈0.7030，作对齐校验）")
    base_rows = rows
    anchor_rows: dict[str, dict[str, float]] = {}

    for arm in ARMS:
        Xd, yd, md = joblib.load(CACHE / f"dev_d4000_p1500_n0_rrf_bm25_sparse_f24_{arm}.joblib")
        Xt, yt, mt = joblib.load(CACHE / f"test_d4000_p1500_n0_rrf_bm25_sparse_f24_{arm}.joblib")
        g2, gs2, rows2, agg2, ceil2, ids2 = train_eval(Xd, yd, md, Xt, yt, mt, c26)
        log(f"{arm} GBDT 全池 nDCG@10={agg2['ndcg@10']:.4f} 上限@25={ceil2[25]:.4f}")
        idx2 = {m["qid"]: i for i, m in enumerate(mt)}
        ot2 = c26.offs(mt)

        # 池侧配对 bootstrap（全 2000）
        cur = {r["qid"]: r["ndcg@10"] for r in rows2}
        bas = {r["qid"]: r["ndcg@10"] for r in rows_b}
        common = sorted(set(cur) & set(bas))
        d, lo, hi = paired_bootstrap([cur[q] for q in common], [bas[q] for q in common],
                                     n_boot=2000, seed=42)
        log(f"{arm} 池侧 vs base: Δ={d:+.4f} [{lo:+.4f},{hi:+.4f}]")

        # 300 锚点 BGE
        tops = []
        for qid in anchor_qids:
            i = idx2[qid]
            s, e = ot2[i], ot2[i + 1]
            o = np.argsort(-gs2[s:e])[:KMAX]
            tops.append([mt[i]["ids"][j] for j in o])
        cache = OUT / f"bge_top{KMAX}_n{ANCHOR_N}_{arm}.npz"
        if cache.exists():
            z = np.load(cache)
            sc = z["scores"]
            el = float(z["elapsed"])
            log(f"复用 {cache.name}")
        else:
            ddocs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "text"])
            dtext = {dd: (str(t or "") + "\n" + str(x or ""))[:1500]
                     for dd, t, x in zip(ddocs["doc_id"], ddocs["title"], ddocs["text"])}
            pairs = [(qt_b.get(qid, ""), dtext.get(d, "")) for qid, c in zip(anchor_qids, tops) for d in c]
            log(f"{arm}: BGE {len(pairs)} 对")
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.bge)
            bm = AutoModelForSequenceClassification.from_pretrained(args.bge).eval()
            t0 = time.time()
            sc = c26.score_pairs(tok, bm, pairs, batch=args.batch, tag=f"BGE-{arm}")
            el = time.time() - t0
            np.savez(cache, scores=sc, qids=np.array(anchor_qids), elapsed=el)
            log(f"{arm} BGE 完成 {el:.0f}s {len(pairs)/el:.2f} 对/s")
        orders2 = [list(np.argsort(-sc[i * KMAX:(i + 1) * KMAX])) for i in range(len(anchor_qids))]
        mq = {m["qid"]: m for m in mt}
        agg3, rows3 = c26.evaluate(orders2, [mq[q] for q in anchor_qids], tops)
        d2, lo2, hi2 = paired_bootstrap([r["ndcg@10"] for r in rows3],
                                        [r["ndcg@10"] for r in base_rows], n_boot=2000, seed=42)
        log(f"{arm} BGE K25 nDCG@10={agg3['ndcg@10']:.4f}  Δ vs base={d2:+.4f} [{lo2:+.4f},{hi2:+.4f}]")
        anchor_rows[arm] = {r["qid"]: r["ndcg@10"] for r in rows3}
        res[arm] = {"gbdt": agg2, "ceiling": ceil2, "n": len(mt),
                    "pool_diff": {"diff": round(float(d), 4), "lo": round(float(lo), 4),
                                  "hi": round(float(hi), 4)},
                    "bge_k25": agg3,
                    "bge_diff_vs_base": {"diff": round(float(d2), 4), "lo": round(float(lo2), 4),
                                         "hi": round(float(hi2), 4)}}

    if len(anchor_rows) == 2:
        a, b = anchor_rows["comm"], anchor_rows["minilm"]
        ids = sorted(set(a) & set(b))
        d3, lo3, hi3 = paired_bootstrap([a[q] for q in ids], [b[q] for q in ids], n_boot=2000, seed=42)
        res["comm_vs_minilm_bge_k25"] = {"diff": round(float(d3), 4), "lo": round(float(lo3), 4),
                                         "hi": round(float(hi3), 4)}
        log(f"comm - minilm（BGE K25）: {d3:+.4f} [{lo3:+.4f},{hi3:+.4f}]")

    json.dump(res, open(OUT / "ablation.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n== 候选池两方案消融（BGE K25 端到端） ==")
    print(f"{'arm':8s} {'池召回':>7s} {'GBDT':>7s} {'BGE K25':>8s} {'上限':>6s}  Δ(BGE) vs base")
    for k, v in res.items():
        if not isinstance(v, dict) or "gbdt" not in v or k == "base":
            continue
        print(f"{k:8s} {'':>7s} {v['gbdt']['ndcg@10']:7.4f} {v['bge_k25']['ndcg@10']:8.4f} "
              f"{v['ceiling'][25]:6.4f}  {v['bge_diff_vs_base']['diff']:+.4f} "
              f"[{v['bge_diff_vs_base']['lo']:+.4f},{v['bge_diff_vs_base']['hi']:+.4f}]")


if __name__ == "__main__":
    main()
