"""步骤 12：召回诊断 —— 定位每一路通道到底丢在哪。

不训练、不改索引，只做测量：
  1. 每一路（bm25 / dense / concept）金标的**精确排名**（全库比较，不受 depth 截断影响）
  2. 并集召回、重排候选池在各尺寸下的 pool_recall（复刻 rerank.FeatureBuilder 的池逻辑）
  3. 公式 token 的「问答不对称」：查询公式 token 有多少出现在金标文档里；fml 词的 df 分布
  4. 词面重合上限：金标文档与查询是否共享普通词
  5. 概念通道的可达性：查询/金标是否有概念
  6. 按 natural / symbolic 分层

用法：
    python scripts/12_diagnose_recall.py --n 300
    python scripts/12_diagnose_recall.py --n 0 --depth 4000      # 全量（慢）
    python scripts/12_diagnose_recall.py --n 300 --no-formula-df # 跳过 fml df 统计（省内存）

产出：
    results/diagnosis/summary.json
    results/diagnosis/recall_curve.csv
    results/diagnosis/per_query.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.index import _topk  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, save_json, set_seed, tokenize  # noqa: E402

log = get_logger("12_diagnose")

KS = [10, 50, 100, 200, 500, 1000, 2000, 4000, 8000]
POOL_SIZES = [100, 300, 500, 1000, 1500, 2000, 3000, 4000]


# --------------------------------------------------------------------------- #
# 打分
# --------------------------------------------------------------------------- #
def _scores_bm25(r: Retriever, text: str) -> np.ndarray | None:
    q = r.bm25.vectorizer.transform([text])
    if q.nnz == 0:
        return None
    return np.asarray((r.bm25.matrix @ q.T).todense()).ravel()


def _scores_dense(r: Retriever, text: str) -> np.ndarray:
    q = r.dense.encode_query(text)
    return r.dense.embeddings @ q


def _scores_concept(r: Retriever, weights: dict[str, float]) -> np.ndarray | None:
    concepts = [c for c in weights if c in r.concept.vocab]
    if not concepts:
        return None
    idx = np.asarray([r.concept.vocab[c] for c in concepts], dtype=np.int32)
    vals = np.asarray([weights[c] for c in concepts], dtype=np.float32)
    q = sparse.csr_matrix(
        (vals, (np.zeros(len(idx), dtype=np.int32), idx)),
        shape=(1, r.concept.matrix.shape[1]),
    )
    return np.asarray((r.concept.matrix @ q.T).todense()).ravel()


def _exact_rank(scores: np.ndarray | None, gold_idx: list[int]) -> tuple[int | None, float]:
    """金标在全库中的精确名次（并列取乐观名次），以及它的最高分。"""
    if scores is None or not gold_idx:
        return None, 0.0
    s = scores[gold_idx]
    best = float(s.max())
    if best <= 0:
        return None, best
    rank = int((scores > best).sum()) + 1
    return rank, best


def _tie_stats(scores: np.ndarray | None, gold_idx: list[int]) -> tuple[int | None, int]:
    """金标分数之上/并列的文档数。并列很多时，精确名次取决于任意的 tie-break。"""
    if scores is None or not gold_idx:
        return None, 0
    best = float(scores[gold_idx].max())
    if best <= 0:
        return None, 0
    return int((scores > best).sum()), int((scores == best).sum())


def _top_run(scores: np.ndarray | None, doc_ids: list[str], depth: int):
    if scores is None:
        return np.array([], dtype=int), np.array([], dtype=np.float32)
    idx = _topk(scores, depth)
    vals = scores[idx]
    keep = vals > 0
    return idx[keep], vals[keep]


def _pool_order(runs: dict[str, tuple[np.ndarray, np.ndarray]], doc_ids: list[str]) -> list[str]:
    """复刻 rerank.FeatureBuilder：每路 min-max 后取「各路最大归一化分数」降序。"""
    pool_score: dict[str, float] = {}
    for name, (idx, vals) in runs.items():
        if len(idx) == 0:
            continue
        hi, lo = float(vals[0]), float(vals[-1])
        span = hi - lo
        for i, v in zip(idx, vals):
            norm = (float(v) - lo) / span if span > 1e-9 else 1.0
            doc = doc_ids[int(i)]
            if norm > pool_score.get(doc, -1.0):
                pool_score[doc] = norm
    return [d for d, _ in sorted(pool_score.items(), key=lambda kv: -kv[1])]


def _rank_in_list(ranked: list[str], gold: set[str]) -> int | None:
    for i, d in enumerate(ranked, start=1):
        if d in gold:
            return i
    return None


def _rrf(runs: dict[str, list[tuple[str, float]]], weights: dict[str, float], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion：只用名次，不用分数，避免 min-max 把每路第一名都放大到 1.0。"""
    acc: dict[str, float] = {}
    for name, docs in runs.items():
        w = float(weights.get(name, 0.0))
        if w == 0:
            continue
        for rank, (doc, _) in enumerate(docs, start=1):
            acc[doc] = acc.get(doc, 0.0) + w / (k + rank)
    return [d for d, _ in sorted(acc.items(), key=lambda kv: -kv[1])]


# --------------------------------------------------------------------------- #
# 公式 df：fml 词到底有多稀有
# --------------------------------------------------------------------------- #
def _formula_df(r: Retriever) -> dict:
    vocab = r.bm25.vectorizer.vocabulary_
    fml_terms = [t for t in vocab if t.startswith("fml")]
    out = {"n_terms": len(vocab), "n_fml_terms": len(fml_terms)}
    if not fml_terms:
        return out
    csc = r.bm25.matrix.tocsc()
    df = np.diff(csc.indptr)
    fml_df = np.asarray([df[vocab[t]] for t in fml_terms])
    out.update(
        {
            "fml_df_median": float(np.median(fml_df)),
            "fml_df_mean": float(fml_df.mean()),
            "fml_df1_share": float((fml_df <= 1).mean()),
            "fml_df_le3_share": float((fml_df <= 3).mean()),
            "fml_df_ge10_share": float((fml_df >= 10).mean()),
        }
    )
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=300, help="抽样查询数，0 = 全部")
    parser.add_argument("--depth", type=int, default=4000, help="池/并集统计的截断深度")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-formula-df", action="store_true")
    parser.add_argument("--no-per-query", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    if args.dataset:
        cfg.set("dataset.name", args.dataset)
    dataset = cfg.get("dataset.name", "mse")
    set_seed(args.seed)

    processed = cfg.path("processed") / dataset
    queries = pd.read_parquet(processed / f"queries_{args.split}.parquet")
    if args.n and len(queries) > args.n:
        queries = queries.sample(n=args.n, random_state=args.seed).reset_index(drop=True)
    log.info("诊断 %d 条查询（split=%s）", len(queries), args.split)

    t0 = time.time()
    r = Retriever(cfg)
    doc_ids = list(r.bm25.doc_ids)
    doc_index = {d: i for i, d in enumerate(doc_ids)}
    log.info("索引加载完成，%.1fs；文档 %d", time.time() - t0, len(doc_ids))
    log.info("当前融合权重: %s", r.weights)

    # 金标文档正文（只取需要的行）
    gold_ids = {g for g in queries["gold"].tolist() for g in _as_list(g)}
    try:
        table = pq.read_table(
            processed / "docs.parquet", columns=["doc_id", "text", "n_chars"],
            filters=[("doc_id", "in", sorted(gold_ids))],
        )
        gold_df = table.to_pandas().set_index("doc_id")
    except Exception as exc:  # 过滤失败时退回全量
        log.warning("过滤读取失败（%s），改为全量读取", exc)
        gold_df = pd.read_parquet(processed / "docs.parquet", columns=["doc_id", "text", "n_chars"]).set_index("doc_id")
    log.info("金标文档 %d 条", len(gold_df))

    # 金标文档的概念数
    concepts = pd.read_parquet(processed / "concepts.parquet")
    gold_concept_cnt = concepts.groupby("doc_id").size().to_dict()
    del concepts

    # fml 词 df
    formula_df = {}
    if not args.no_formula_df:
        t = time.time()
        formula_df = _formula_df(r)
        log.info("fml 词 df 统计完成，%.1fs: %s", time.time() - t, formula_df)

    rows: list[dict] = []
    t = time.time()
    for qi, row in enumerate(queries.itertuples(index=False)):
        text = str(row.text)
        tags = _as_list(getattr(row, "tags", []))
        gold = _as_list(row.gold)
        gold_set = set(gold)
        gold_idx = [doc_index[g] for g in gold if g in doc_index]
        qtype = str(getattr(row, "qtype", "unknown"))

        weights = r.concept_weights(text, tags, expand=False)
        s_bm25 = _scores_bm25(r, text)
        s_dense = _scores_dense(r, text)
        s_concept = _scores_concept(r, weights) if weights else None

        rank_bm25, score_bm25 = _exact_rank(s_bm25, gold_idx)
        rank_dense, _ = _exact_rank(s_dense, gold_idx)
        rank_concept, _ = _exact_rank(s_concept, gold_idx)
        min_rank = min([x for x in (rank_bm25, rank_dense, rank_concept) if x], default=None)
        gb, tb = _tie_stats(s_bm25, gold_idx)
        gd, td = _tie_stats(s_dense, gold_idx)
        gc, tc = _tie_stats(s_concept, gold_idx)

        # 并集 / 池（只在 depth 内）
        runs = {}
        for name, s in (("bm25", s_bm25), ("dense", s_dense), ("concept", s_concept)):
            idx, vals = _top_run(s, doc_ids, args.depth)
            runs[name] = (idx, vals)
        runs_list = {
            name: [(doc_ids[int(i)], float(v)) for i, v in zip(idx, vals)]
            for name, (idx, vals) in runs.items()
        }
        fused = [d for d, _ in r.fuse(runs_list, ["bm25", "dense", "concept"])]
        rank_fused = _rank_in_list(fused, gold_set)
        rank_rrf = _rank_in_list(_rrf(runs_list, r.weights), gold_set)
        rank_rrf_low = _rank_in_list(_rrf(runs_list, {"bm25": 0.2, "dense": 0.0, "concept": 1.0}), gold_set)
        rank_rrf_eq = _rank_in_list(_rrf(runs_list, {"bm25": 1.0, "dense": 0.0, "concept": 1.0}), gold_set)

        pool = _pool_order(runs, doc_ids)
        pool_rank = _rank_in_list(pool, gold_set)

        # 公式 / 词面
        q_tokens = tokenize(text)
        q_fml = [t for t in q_tokens if t.startswith("fml")]
        q_words = [t for t in q_tokens if not t.startswith("fml") and t != "formula"]
        g_text = str(gold_df.loc[gold[0]].text) if gold and gold[0] in gold_df.index else ""
        d_tokens = tokenize(g_text)
        d_fml = {t for t in d_tokens if t.startswith("fml")}
        d_words = {t for t in d_tokens if not t.startswith("fml") and t != "formula"}
        q_word_set = {t for t in q_words}

        bm25_vocab = r.bm25.vectorizer.vocabulary_
        oov = sum(1 for t in q_tokens if t not in bm25_vocab)
        fml_oov = sum(1 for t in q_fml if t not in bm25_vocab)

        q_concepts = len(weights)
        gold_concepts = int(gold_concept_cnt.get(gold[0], 0)) if gold else 0

        rows.append(
            {
                "qid": str(row.qid),
                "qtype": qtype,
                "q_len": len(text),
                "gold_len": len(g_text),
                "q_tokens": len(q_tokens),
                "q_fml": len(q_fml),
                "q_words": len(q_words),
                "q_oov_rate": round(oov / max(1, len(q_tokens)), 4),
                "q_fml_oov_rate": round(fml_oov / max(1, len(q_fml)), 4),
                "gold_concepts": gold_concepts,
                "q_concepts": q_concepts,
                "word_overlap": len(q_word_set & d_words),
                "word_jaccard": round(len(q_word_set & d_words) / max(1, len(q_word_set | d_words)), 4),
                "fml_overlap": len({t for t in q_fml} & d_fml),
                "fml_jaccard": round(len({t for t in q_fml} & d_fml) / max(1, len({t for t in q_fml} | d_fml)), 4),
                "bm25_rank": rank_bm25,
                "dense_rank": rank_dense,
                "concept_rank": rank_concept,
                "bm25_greater": gb,
                "bm25_ties": tb,
                "dense_greater": gd,
                "dense_ties": td,
                "concept_greater": gc,
                "concept_ties": tc,
                "concept_empty": s_concept is None,
                "bm25_score": round(score_bm25, 4),
                "union_rank": min_rank,
                "fused_rank": rank_fused,
                "rrf_rank": rank_rrf,
                "rrf_low_rank": rank_rrf_low,
                "rrf_eq_rank": rank_rrf_eq,
                "pool_rank": pool_rank,
                "pool_size": len(pool),
            }
        )
        if (qi + 1) % 100 == 0:
            log.info("已处理 %d/%d，%.1fs", qi + 1, len(queries), time.time() - t)

    df = pd.DataFrame(rows)
    log.info("诊断完成，%.1fs", time.time() - t)

    # ------------------------------------------------------------------ #
    # 汇总
    # ------------------------------------------------------------------ #
    def _found_rate(col: str) -> float:
        return float(df[col].notna().mean())

    def _recall(col: str, k: int) -> float:
        return float(((df[col].notna()) & (df[col] <= k)).mean())

    channels = ["bm25", "dense", "concept", "union", "fused", "pool", "rrf", "rrf_low", "rrf_eq"]
    curve = []
    for ch in channels:
        col = f"{ch}_rank"
        for k in KS:
            curve.append({"channel": ch, "k": k, "recall": round(_recall(col, k), 4)})
    curve_df = pd.DataFrame(curve)

    pool_curve = []
    for s in POOL_SIZES:
        pool_curve.append(
            {"pool_size": s, "recall": round(float(((df["pool_rank"].notna()) & (df["pool_rank"] <= s)).mean()), 4)}
        )

    def _hit_prob(g, t, k: int) -> float:
        if g is None or pd.isna(g) or not t:
            return 0.0
        return min(1.0, max(0.0, (k - float(g)) / float(t)))

    tie_aware = {}
    for ch in ("bm25", "dense", "concept"):
        gcol, tcol = f"{ch}_greater", f"{ch}_ties"
        ties = df[tcol].fillna(0).astype(int)
        row = {
            "mean_ties": round(float(ties.mean()), 1),
            "median_ties": int(ties.median()),
            "ties_gt_100_share": round(float((ties > 100).mean()), 4),
        }
        for k in (10, 100):
            row[f"hit@{k}_opt"] = round(float(((df[gcol].notna()) & (df[gcol] < k)).mean()), 4)
            row[f"hit@{k}_exp"] = round(
                float(df.apply(lambda r: _hit_prob(r[gcol], r[tcol], k), axis=1).mean()), 4
            )
            row[f"hit@{k}_pess"] = round(
                float(((df[gcol].notna()) & (df[gcol] + ties <= k)).mean()), 4
            )
        tie_aware[ch] = row

    union_hit10_exp = float(
        df.apply(
            lambda r: 1.0
            - np.prod([1.0 - _hit_prob(r[f"{c}_greater"], r[f"{c}_ties"], 10) for c in ("bm25", "dense", "concept")]),
            axis=1,
        ).mean()
    )

    q_with_fml = df[df["q_fml"] > 0]
    fml_no_match = (q_with_fml["fml_overlap"] == 0).mean() if len(q_with_fml) else 0.0
    no_word_overlap = float((df["word_overlap"] == 0).mean())
    concept_gold_empty = float((df["gold_concepts"] == 0).mean())
    q_concept_empty = float((df["q_concepts"] == 0).mean())

    by_qtype = {}
    for qt, sub in df.groupby("qtype"):
        by_qtype[qt] = {
            "n": int(len(sub)),
            "bm25_found": round(float(sub["bm25_rank"].notna().mean()), 4),
            "concept_found": round(float(sub["concept_rank"].notna().mean()), 4),
            "union@depth": round(float(sub["union_rank"].notna().mean()), 4),
            "pool@1500": round(float(((sub["pool_rank"].notna()) & (sub["pool_rank"] <= 1500)).mean()), 4),
            "fused@10": round(float(((sub["fused_rank"].notna()) & (sub["fused_rank"] <= 10)).mean()), 4),
        }

    summary = {
        "dataset": dataset,
        "split": args.split,
        "n_queries": int(len(df)),
        "depth": args.depth,
        "weights": r.weights,
        "found_rate": {ch: round(_found_rate(f"{ch}_rank"), 4) for ch in channels},
        "recall_at": {
            ch: {str(k): round(_recall(f"{ch}_rank", k), 4) for k in KS} for ch in channels
        },
        "pool_curve": pool_curve,
        "tie_aware": tie_aware,
        "union_hit@10_exp": round(union_hit10_exp, 4),
        "formula": {
            **formula_df,
            "q_with_fml_rate": round(float((df["q_fml"] > 0).mean()), 4),
            "q_fml_mean": round(float(df["q_fml"].mean()), 2),
            "fml_no_match_rate": round(float(fml_no_match), 4),
            "fml_overlap_mean": round(float(df["fml_overlap"].mean()), 2),
            "q_oov_rate_mean": round(float(df["q_oov_rate"].mean()), 4),
            "q_fml_oov_rate_mean": round(float(df["q_fml_oov_rate"].mean()), 4),
        },
        "lexical": {
            "no_word_overlap_rate": round(no_word_overlap, 4),
            "word_overlap_mean": round(float(df["word_overlap"].mean()), 2),
            "word_jaccard_mean": round(float(df["word_jaccard"].mean()), 4),
        },
        "concept": {
            "q_concept_empty_rate": round(q_concept_empty, 4),
            "gold_concept_empty_rate": round(concept_gold_empty, 4),
            "q_concepts_mean": round(float(df["q_concepts"].mean()), 2),
            "gold_concepts_mean": round(float(df["gold_concepts"].mean()), 2),
            "concept_channel_empty_rate": round(float(df["concept_empty"].mean()), 4),
        },
        "by_qtype": by_qtype,
        "elapsed_s": round(time.time() - t0, 1),
    }

    # 结论
    verdicts = []
    found = summary["found_rate"]
    if formula_df.get("fml_df1_share", 0) > 0.8:
        verdicts.append(
            f"公式 token 极度稀有：{formula_df['fml_df1_share']:.0%} 的 fml 词只出现在 1 篇文档里（df=1），BM25 无法靠它召回。"
        )
    if summary["formula"]["q_with_fml_rate"] > 0.2 and summary["formula"]["fml_no_match_rate"] > 0.6:
        verdicts.append(
            f"{summary['formula']['q_with_fml_rate']:.0%} 的查询带公式，其中 {summary['formula']['fml_no_match_rate']:.0%} 的金标文档与查询没有共享任何公式 token —— 问答公式不对称。"
        )
    if no_word_overlap > 0.2:
        verdicts.append(f"{no_word_overlap:.0%} 的查询与金标文档没有任何普通词重合，词面召回存在硬上限。")
    if concept_gold_empty > 0.05:
        verdicts.append(f"{concept_gold_empty:.0%} 的金标文档没有任何概念，概念通道对这些查询天生不可达。")
    if summary["formula"]["q_fml_oov_rate_mean"] > 0.3:
        verdicts.append(
            f"查询公式 token 的 OOV 率 {summary['formula']['q_fml_oov_rate_mean']:.0%}：近一半公式词根本不在索引里，"
            "它们只抬高 BM25 的 idf 噪声，不会带来任何匹配。"
        )
    if found["bm25"] < 0.7:
        verdicts.append(f"BM25 全库只能命中 {found['bm25']:.0%} 的金标，词面通道本身召回不足。")
    if tie_aware["concept"]["median_ties"] >= 50:
        verdicts.append(
            f"概念通道存在大量并列分数（中位 {tie_aware['concept']['median_ties']} 篇同分，"
            f"{tie_aware['concept']['ties_gt_100_share']:.0%} 的查询并列超过 100 篇）：concept/union 的 R@k 是乐观上界，"
            "实际 top-10 接近随机，必须靠 tie-break（BM25 分数/文档先验/学习排序）才能兑现。"
        )
    pool_1500 = next((p["recall"] for p in pool_curve if p["pool_size"] == 1500), 0.0)
    pool_3000 = next((p["recall"] for p in pool_curve if p["pool_size"] == 3000), 0.0)
    if pool_3000 - pool_1500 > 0.02:
        verdicts.append(
            f"候选池 1500→3000 的召回 {pool_1500:.3f}→{pool_3000:.3f}（+{pool_3000 - pool_1500:.3f}），扩池有直接收益。"
        )
    summary["verdicts"] = verdicts

    out_dir = Path(args.out) if args.out else cfg.path("results") / "diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "summary.json", summary)
    curve_df.to_csv(out_dir / "recall_curve.csv", index=False, encoding="utf-8-sig")
    if not args.no_per_query:
        df.to_csv(out_dir / "per_query.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------ #
    print("\n## 各通道金标召回（全库精确名次，并列取乐观名次）\n")
    print("| channel | found | " + " | ".join(f"R@{k}" for k in KS) + " |")
    print("|---" * (len(KS) + 2) + "|")
    for ch in channels:
        vals = summary["recall_at"][ch]
        print(f"| {ch} | {found[ch]:.3f} | " + " | ".join(f"{vals[str(k)]:.3f}" for k in KS) + " |")

    print("\n## 并列修正（同名次下的真实不确定性）\n")
    print("| channel | 中位并列 | 并列>100占比 | hit@10 opt | hit@10 exp | hit@10 pess | hit@100 exp |")
    print("|---|---|---|---|---|---|---|")
    for ch, d in tie_aware.items():
        print(
            f"| {ch} | {d['median_ties']} | {d['ties_gt_100_share']:.3f} | {d['hit@10_opt']:.3f} | "
            f"{d['hit@10_exp']:.3f} | {d['hit@10_pess']:.3f} | {d['hit@100_exp']:.3f} |"
        )
    print(f"\n- 三路并集 hit@10 期望值（近似独立）: {union_hit10_exp:.3f}")

    print("\n## 候选池曲线\n")
    print("| pool | " + " | ".join(str(p["pool_size"]) for p in pool_curve) + " |")
    print("|---" * (len(pool_curve) + 1) + "|")
    print("| recall | " + " | ".join(f"{p['recall']:.3f}" for p in pool_curve) + " |")

    print("\n## 分层\n")
    print("| qtype | n | bm25 found | concept found | union@depth | pool@1500 | fused@10 |")
    print("|---|---|---|---|---|---|---|")
    for qt, d in by_qtype.items():
        print(
            f"| {qt} | {d['n']} | {d['bm25_found']:.3f} | {d['concept_found']:.3f} | "
            f"{d['union@depth']:.3f} | {d['pool@1500']:.3f} | {d['fused@10']:.3f} |"
        )

    print("\n## 公式 / 词面 / 概念\n")
    print(f"- 带公式的查询: {summary['formula']['q_with_fml_rate']:.1%}，平均 {summary['formula']['q_fml_mean']} 个公式 token")
    print(f"- 金标与查询公式零重合: {summary['formula']['fml_no_match_rate']:.1%}")
    print(f"- 金标与查询普通词零重合: {no_word_overlap:.1%}，平均重合 {summary['lexical']['word_overlap_mean']} 个词")
    print(f"- 查询 OOV 率: {summary['formula']['q_oov_rate_mean']:.2%}（公式 token OOV {summary['formula']['q_fml_oov_rate_mean']:.2%}）")
    print(f"- 查询无概念: {q_concept_empty:.1%}；金标无概念: {concept_gold_empty:.1%}")
    if formula_df:
        print(f"- fml 词数 {formula_df['n_fml_terms']}，df 中位数 {formula_df['fml_df_median']}，df=1 占 {formula_df['fml_df1_share']:.1%}")

    print("\n## 结论\n")
    for v in verdicts or ["没有触发明显的单点瓶颈，继续看分层与池曲线。"]:
        print(f"- {v}")
    print(f"\n结果已写入 {out_dir}")
    log.info("summary: %s", out_dir / "summary.json")


if __name__ == "__main__":
    main()
