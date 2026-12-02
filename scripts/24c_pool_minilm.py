"""步骤 24c：MiniLM 作为候选通道的金标名次分布 —— 量化「补池」能救回多少查询。

对 test 2000 条查询，用 docs_300000.npy（MiniLM 归一化向量）全库打分，统计：
  - MiniLM 单通道 Recall@10/100/1500/4000
  - 当前 RRF-1500 池里缺金标的查询中，MiniLM 把金标排到第几
  - RRF 池 ∪ MiniLM top-K 的合并池召回
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROC = ROOT / "data" / "processed" / "mse"
MINILM = ROOT / "diagnosis_out" / "minilm"
CACHE = ROOT / "diagnosis_out" / "cache"
OUT = ROOT / "diagnosis_out" / "semantic"

DOC_CHUNK = 5000


def main() -> None:
    docs = pd.read_parquet(PROC / "docs.parquet", columns=["doc_id"])
    doc_index = {d: i for i, d in enumerate(docs["doc_id"].tolist())}
    E = np.load(MINILM / "docs_300000.npy")
    qz = np.load(OUT / "qemb_test.npz")
    qmap = {q: e for q, e in zip(qz["qids"].tolist(), qz["emb"])}

    X, y, meta = joblib.load(CACHE / "test_d4000_p1500_n0_rrf.joblib")
    qids = [m["qid"] for m in meta]
    Q = np.stack([qmap[q] for q in qids]).astype(np.float32)  # (2000,384)
    gold_idx = np.array([doc_index[m["gold"][0]] for m in meta])
    gold_sc = (E[gold_idx] * Q).sum(1)

    counts = np.zeros(len(qids), dtype=np.int64)  # 分数严格高于金标的文档数（并列按乐观处理）
    for st in range(0, E.shape[0], DOC_CHUNK):
        D = E[st:st + DOC_CHUNK]
        S = D @ Q.T                                  # (chunk, 2000)
        counts += (S > gold_sc[None, :]).sum(0)
    rank = counts + 1

    in_pool = np.array([1 if set(m["gold"]) & set(m["ids"]) else 0 for m in meta], dtype=bool)
    res = {"n": len(qids), "pool_recall_rrf": float(in_pool.mean())}
    for k in (10, 100, 1500, 4000):
        res[f"minilm_recall@{k}"] = float((rank <= k).mean())
    miss = ~in_pool
    res["n_missing"] = int(miss.sum())
    for k in (10, 100, 1500, 4000):
        res[f"missing_minilm_r@{k}"] = float((rank[miss] <= k).mean())
    res["missing_median_rank"] = float(np.median(rank[miss]))
    res["missing_rank_p25"] = float(np.percentile(rank[miss], 25))
    res["missing_rank_p75"] = float(np.percentile(rank[miss], 75))

    # 合并池：RRF-1500 ∪ MiniLM top-K（K=1500 与 4000 两档）
    for K in (1500, 4000):
        union = in_pool | (rank <= K)
        res[f"union_pool_recall_K{K}"] = float(union.mean())
        res[f"union_new_queries_K{K}"] = int((union & ~in_pool).sum())

    json.dump(res, open(OUT / "pool_minilm.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    np.save(OUT / "minilm_gold_rank.npy", rank)

    # 保守端到端估计：已入池查询沿用语义重排的实际水平，缺失查询按「仅 MiniLM」排序
    ndcg_minilm = np.where(rank <= 10, 1.0 / np.log2(rank + 1), 0.0)
    res["minilm_ndcg@10"] = float(ndcg_minilm.mean())
    res["missing_minilm_ndcg@10"] = float(ndcg_minilm[miss].mean())
    sem_ndcg = 0.7314  # 24 脚本 semantic 变体实测
    est = (sem_ndcg * len(qids) + ndcg_minilm[miss].sum()) / len(qids)
    res["est_ndcg@10_semantic_plus_minilm_pool"] = round(float(est), 4)
    res["note"] = ("估计假设：已入池 1726 条维持 semantic 变体实测 0.7314 的总体水平；"
                   "274 条缺失查询按 MiniLM 余弦单通道排序（相对混合重排是保守下界）")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
