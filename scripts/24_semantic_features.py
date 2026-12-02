"""步骤 24：语义 / 图 / 标签特征 + 四种改进的离线对照（同一池、同一协议）。

复用 diagnosis_out/cache 的 dev/test RRF-1500 特征缓存（X 21 维，2000 查询 × 1500 池），
在其上追加三组新特征，然后逐项对照：

  V0 baseline        : X，随机负例 200
  V1 +semantic       : X + MiniLM 余弦 / 池内语义名次 / top5 / 语义间距
  V2 +tag_debias     : X + 同线程重复标记 / 查询标签 IDF 归一化重合
  V3 +sib_pos        : 同标题兄弟答案标为正例（假负例清洗）
  V4 +hard_neg       : 用一阶段模型分数选难负例（替代随机采样）
  V5 full            : 语义 + 标签去偏 + 图特征 + 兄弟正例 + 难负例

用法：
    python scripts/24_semantic_features.py --smoke     # 50 查询冒烟
    python scripts/24_semantic_features.py             # 全量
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
from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.utils import load_json  # noqa: E402

CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "semantic"
MINILM = ROOT / "diagnosis_out" / "minilm"
PROC = ROOT / "data" / "processed" / "mse"
MODEL_DIR = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"

KS = [10, 100]
PARAMS = dict(
    objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
    num_leaves=31, min_child_samples=40, feature_fraction=0.9,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    lambdarank_truncation_level=20, num_threads=4, seed=42, verbose=-1,
)
ROUNDS = 150
EXTRA_NAMES = ["sem_cos", "sem_pool_rank_inv", "sem_top5", "sem_margin",
               "tag_thread_sib", "tag_idf_ratio",
               "g_dist_inv", "g_same_comm", "g_nbr_hits"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 编码
def _load_model():
    from transformers import AutoModel, AutoTokenizer
    snap = sorted(MODEL_DIR.iterdir())[0]
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    model = AutoModel.from_pretrained(str(snap), local_files_only=True).eval()
    model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return tok, model


def encode(texts, tok, model, batch=256, max_length=256):
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    lens = [len(x) for x in tok(texts, truncation=True, max_length=max_length,
                               add_special_tokens=False)["input_ids"]]
    order = np.argsort(np.asarray(lens))
    with torch.inference_mode():
        for st in range(0, len(order), batch):
            idx = order[st:st + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            out[idx] = torch.nn.functional.normalize(e, dim=-1).numpy()
    return out


def get_query_emb(split: str) -> tuple[dict, np.ndarray]:
    path = OUT / f"qemb_{split}.npz"
    qdf = pd.read_parquet(PROC / f"queries_{split}.parquet", columns=["qid", "text"])
    if path.exists():
        z = np.load(path)
        return dict(zip(z["qids"].tolist(), z["emb"]))
    tok, model = _load_model()
    log(f"编码 {split} 查询 {len(qdf)} 条")
    emb = encode(qdf["text"].astype(str).tolist(), tok, model)
    np.savez(path, qids=np.array(qdf["qid"].tolist()), emb=emb)
    return dict(zip(qdf["qid"].tolist(), emb))


# ---------------------------------------------------------------- 额外特征
def compute_extra(split, meta, Xrows, qemb, E, doc_index, doc_tags, doc_conc,
                  neighbors, community, qtags, tag_idf, titles, doc_title_count):
    off = np.zeros(len(meta) + 1, dtype=np.int64)
    for i, m in enumerate(meta):
        off[i + 1] = off[i] + len(m["ids"])
    N = int(off[-1])
    Z = np.zeros((N, len(EXTRA_NAMES)), dtype=np.float32)
    t0 = time.time()
    for qi, m in enumerate(meta):
        s, e = off[qi], off[qi + 1]
        ids = m["ids"]
        qc = qtags.get(m["qid"], set())
        qf = float(sum(tag_idf.get(t, 0.0) for t in qc) or 1.0)

        # ---- 语义特征
        qe = qemb[m["qid"]]
        idxs = np.fromiter((doc_index[d] for d in ids), dtype=np.int32, count=len(ids))
        D = np.asarray(E[idxs], dtype=np.float32)
        cos = D @ qe
        order = np.argsort(-cos)
        rank = np.empty(len(ids), dtype=np.int32)
        rank[order] = np.arange(1, len(ids) + 1)
        Z[s:e, 0] = cos
        Z[s:e, 1] = 1.0 / rank
        Z[s:e, 2] = (rank <= 5).astype(np.float32)
        Z[s:e, 3] = cos - float(np.median(cos))

        # ---- 标签去偏
        tc = {}
        for d in ids:
            t = titles.get(d, "")
            if t:
                tc[t] = tc.get(t, 0) + 1
        qt_c, qt_n = qc, len(qc) or 1
        for i, d in enumerate(ids):
            t = titles.get(d, "")
            if t and tc.get(t, 0) > 1:
                Z[s + i, 4] = 1.0
            inter = qt_c & doc_tags.get(d, set())
            Z[s + i, 5] = sum(tag_idf.get(x, 0.0) for x in inter) / qf

        # ---- 图特征
        nbr1 = set()
        for c in qc:
            for nb, _ in neighbors.get(c, [])[:5]:
                nbr1.add(nb)
        qcomms = {community.get(c) for c in qc if c in community}
        for i, d in enumerate(ids):
            best, same, hits = 3, 0, 0
            for c in doc_conc.get(d, ()):
                if c in qc or c in nbr1:
                    hits += 1
                    best = min(best, 1 if c in qc else 2)
                if community.get(c) in qcomms:
                    same = 1
            Z[s + i, 6] = 1.0 / best
            Z[s + i, 7] = float(same)
            Z[s + i, 8] = float(min(hits, 3)) / 3.0
        if (qi + 1) % 500 == 0:
            log(f"  {split} 额外特征 {qi+1}/{len(meta)}（{time.time()-t0:.0f}s）")
    return Z


# ---------------------------------------------------------------- 训练 / 评测
def sample_rows(meta, off, y, X, labels=None, neg=200, exclude=None,
                hard_scores=None, hard_n=50, seed=42):
    rng = np.random.default_rng(seed)
    xs, ys, gs = [], [], []
    for qi, m in enumerate(meta):
        s, e = off[qi], off[qi + 1]
        yy = labels[s:e] if labels is not None else y[s:e]
        ex = exclude[qi] if exclude is not None else set()
        pos = list(np.flatnonzero(yy == 1))
        negi = [i for i in np.flatnonzero(yy == 0) if m["ids"][i] not in ex]
        if hard_scores is not None:
            sc = hard_scores[s:e]
            hard = sorted(negi, key=lambda i: -sc[i])[:hard_n]
            hs = set(hard)
            rest = [i for i in negi if i not in hs]
            keep = hard + list(rng.choice(rest, min(len(rest), neg - len(hard)), replace=False))
        else:
            keep = list(rng.choice(negi, min(len(negi), neg), replace=False))
        idx = np.array(sorted(pos + keep), dtype=np.int64)
        xs.append(X[s + idx])
        ys.append(yy[idx])
        gs.append(len(idx))
    return np.vstack(xs), np.concatenate(ys).astype(int), gs


def train(Xtr, ytr, gtr):
    return lgb.train(PARAMS, lgb.Dataset(Xtr, label=ytr, group=gtr), num_boost_round=ROUNDS)


def evaluate(scores, meta, off):
    rows = []
    for qi, m in enumerate(meta):
        s, e = off[qi], off[qi + 1]
        o = np.argsort(-scores[s:e])
        ids = [m["ids"][i] for i in o]
        g = set(m["gold"])
        r = metrics_for_query(ids, list(g), {d: 1.0 for d in g}, KS)
        r["qid"] = m["qid"]
        rows.append(r)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg@10", "recall@10", "recall@100", "mrr@10")}
    return agg, rows


def siblings(meta, titles_doc):
    out = []
    for m in meta:
        ts = {titles_doc.get(g, "") for g in m["gold"]}
        ts.discard("")
        g = set(m["gold"])
        out.append({d for d in m["ids"] if titles_doc.get(d, "") in ts and d not in g})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--neg", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id", "title", "tags"])
    doc_index = {d: i for i, d in enumerate(docs["doc_id"].tolist())}
    titles_doc = {d: (t or "").strip().lower() for d, t in zip(docs["doc_id"], docs["title"])}
    doc_tags = {d: set(t if isinstance(t, (list, tuple)) else [])
                for d, t in zip(docs["doc_id"], docs["tags"])}
    E = np.load(MINILM / "docs_300000.npy", mmap_mode="r")

    conc = pd.read_parquet(PROC / "concepts.parquet", columns=["doc_id", "concept"])
    doc_conc = {}
    for d, c in zip(conc["doc_id"].tolist(), conc["concept"].tolist()):
        doc_conc.setdefault(d, []).append(c)
    neighbors = load_json(PROC / "neighbors.json")
    community = load_json(PROC / "communities.json")
    vocab = load_json(PROC / "vocab.json")
    from mathrag.concepts import ConceptExtractor
    extractor = ConceptExtractor(vocab)

    qcon = {}
    for split in ("dev", "test"):
        q = pd.read_parquet(PROC / f"queries_{split}.parquet", columns=["qid", "text", "tags"])
        for qid, text, tags in zip(q["qid"], q["text"], q["tags"]):
            qcon[(split, qid)] = extractor.from_tags(tags) | extractor.from_text(text)

    total = max(1, len(docs))
    from collections import Counter
    tagcount = Counter()
    for t in doc_tags.values():
        tagcount.update(t)
    tag_idf = {t: float(np.log((total + 1) / (c + 1))) for t, c in tagcount.items()}

    qemb = {s: get_query_emb(s) for s in ("dev", "test")}

    offs, metas, Xs, ys, extras = {}, {}, {}, {}, {}
    for split in ("dev", "test"):
        Xb, y, meta = joblib.load(CACHE / f"{split}_d4000_p1500_n0_rrf.joblib")
        if args.smoke:
            meta = meta[:50]
            nrow = sum(len(m["ids"]) for m in meta)
            Xb, y = Xb[:nrow], y[:nrow]
        off = np.zeros(len(meta) + 1, dtype=np.int64)
        for i, m in enumerate(meta):
            off[i + 1] = off[i] + len(m["ids"])
        offs[split], metas[split], Xs[split], ys[split] = off, meta, Xb, y
        cache_path = OUT / f"extra_{split}{'_smoke' if args.smoke else ''}.npy"
        if cache_path.exists():
            Z = np.load(cache_path)
            log(f"加载已有额外特征 {cache_path.name}")
        else:
            log(f"计算 {split} 额外特征（{len(meta)} 查询 × {int(off[-1])} 行）")
            Z = compute_extra(split, meta, Xb, qemb[split], E, doc_index, doc_tags, doc_conc,
                              neighbors, community, {m["qid"]: qcon[(split, m["qid"])] for m in meta},
                              tag_idf, titles_doc, None)
            np.save(cache_path, Z)
        extras[split] = Z

    sib = {s: siblings(metas[s], titles_doc) for s in ("dev", "test")}
    sib_stat = {"dev_q": sum(1 for x in sib["dev"] if x), "dev_docs": sum(len(x) for x in sib["dev"]),
                "test_q": sum(1 for x in sib["test"] if x), "test_docs": sum(len(x) for x in sib["test"])}
    log(f"兄弟答案统计: {sib_stat}")

    pool_recall = float(np.mean([1.0 if set(m["gold"]) & set(m["ids"]) else 0.0 for m in metas["test"]]))
    log(f"test pool_recall={pool_recall:.4f}")

    Xd, yd, md, od = Xs["dev"], ys["dev"], metas["dev"], offs["dev"]
    Xt, yt, mt, ot = Xs["test"], ys["test"], metas["test"], offs["test"]
    Zd, Zt = extras["dev"], extras["test"]
    sem_idx = [0, 1, 2, 3]
    tag_idx = [4, 5]
    graph_idx = [6, 7, 8]

    results, rows_by = {}, {}

    def run(name, cols=None, use_sib=False, hard=False):
        Xd_use = Xd if cols is None else np.hstack([Xd, Zd[:, cols]])
        Xt_use = Xt if cols is None else np.hstack([Xt, Zt[:, cols]])
        labels = None
        if use_sib:
            labels = yd.copy()
            for qi, ss in enumerate(sib["dev"]):
                s, e = od[qi], od[qi + 1]
                for i in range(s, e):
                    if md[qi]["ids"][i - s] in ss:
                        labels[i] = 1
        hs = None
        if hard:
            base = joblib.load(OUT / "_stage1.pkl")
            hs = base.predict(Xd)  # 一阶段模型只在原始 21 维上训练过
        Xtr, ytr, gtr = sample_rows(md, od, yd, Xd_use, labels=labels, neg=args.neg,
                                    hard_scores=hs, hard_n=50)
        model = train(Xtr, ytr, gtr)
        sc = model.predict(Xt_use)
        agg, rows = evaluate(sc, mt, ot)
        results[name] = agg
        rows_by[name] = rows
        log(f"{name:14s} nDCG@10={agg['ndcg@10']:.4f} R@10={agg['recall@10']:.4f} "
            f"R@100={agg['recall@100']:.4f} MRR={agg['mrr@10']:.4f}")
        return model, Xd_use, Xt_use

    log("=== V0 baseline ===")
    run("baseline")
    log("=== V1 +semantic ===")
    run("semantic", sem_idx)
    log("=== V2 +tag_debias ===")
    run("tag_debias", tag_idx)
    log("=== V3 +graph ===")
    run("graph", graph_idx)
    log("=== V4 +sib_pos ===")
    run("sib_pos", None, use_sib=True)
    log("=== V5 两阶段难负例 ===")
    m0, Xd0, Xt0 = run("baseline_stage1", None)
    joblib.dump(m0, OUT / "_stage1.pkl")
    run("hard_neg")
    log("=== V6 full ===")
    run("full", sem_idx + tag_idx + graph_idx, use_sib=True, hard=True)

    diffs = {}
    base = {r["qid"]: r for r in rows_by["baseline"]}
    for name, rows in rows_by.items():
        if name == "baseline":
            continue
        cur = {r["qid"]: r for r in rows}
        ids = sorted(set(base) & set(cur))
        d = {}
        for k in ("ndcg@10", "recall@10", "recall@100"):
            diff, lo, hi = paired_bootstrap([cur[q][k] for q in ids], [base[q][k] for q in ids],
                                            n_boot=2000, seed=42)
            d[k] = {"diff": round(float(diff), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}
        diffs[name] = d

    out = {"pool_recall": pool_recall, "siblings": sib_stat, "variants": results,
           "diff_vs_baseline": diffs, "neg": args.neg, "extra_names": EXTRA_NAMES,
           "n_dev": len(md), "n_test": len(mt)}
    json.dump(out, open(OUT / ("summary_smoke.json" if args.smoke else "summary.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n== 汇总 ==")
    print(f"{'variant':16s} {'nDCG@10':>8s} {'R@10':>7s} {'R@100':>7s}  ΔnDCG [95%CI]")
    for name, v in results.items():
        s = ""
        if name in diffs:
            s = f"  {diffs[name]['ndcg@10']['diff']:+.4f} [{diffs[name]['ndcg@10']['lo']:+.4f},{diffs[name]['ndcg@10']['hi']:+.4f}]"
        print(f"{name:16s} {v['ndcg@10']:8.4f} {v['recall@10']:7.4f} {v['recall@100']:7.4f}{s}")


if __name__ == "__main__":
    main()
