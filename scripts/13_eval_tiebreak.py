"""步骤 13：验证 concept 并列 tie-break 的效果（同批查询 A/B）。

    python scripts/13_eval_tiebreak.py --n 300

对比同一 concept 打分下：
  old = 纯 _topk（并列按内部顺序任意截断）
  new = 用 BM25 全库分数做次级排序
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.evaluate import metrics_for_query, paired_bootstrap  # noqa: E402
from mathrag.retrieve import Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, save_json, set_seed  # noqa: E402

log = get_logger("13_eval_tiebreak")
MEASURES = ["ndcg@10", "recall@10", "mrr@10", "recall@100"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "diagnosis_out" / "step1_tiebreak.json"))
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    retriever = Retriever(cfg)
    depth = args.depth or retriever.depth

    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    queries = pd.read_parquet(processed / f"queries_{args.split}.parquet")
    if args.n and len(queries) > args.n:
        queries = queries.sample(n=args.n, random_state=seed)
    log.info("评测 %d 条查询，depth=%d", len(queries), depth)

    rows = []
    t0 = time.time()
    for i, row in enumerate(queries.itertuples(index=False), start=1):
        gold = _as_list(row.gold)
        grades_list = _as_list(row.gold_grades)
        if len(grades_list) != len(gold):
            grades_list = [1.0] * len(gold)
        grades = {d: float(g) for d, g in zip(gold, grades_list)}

        weights = retriever.concept_weights(row.text, _as_list(row.tags))
        bm25 = retriever.bm25.score_all(row.text)
        old = retriever.concept.search(weights, depth)
        new = retriever.concept.search(weights, depth, tiebreak=bm25)

        old_ids = [d for d, _ in old]
        new_ids = [d for d, _ in new]
        mo = metrics_for_query(old_ids, gold, grades, [10, 100])
        mn = metrics_for_query(new_ids, gold, grades, [10, 100])
        rows.append(
            {
                "qid": str(row.qid),
                **{f"old_{k}": v for k, v in mo.items()},
                **{f"new_{k}": v for k, v in mn.items()},
                "old_rank": next((j + 1 for j, d in enumerate(old_ids) if d in grades), 0),
                "new_rank": next((j + 1 for j, d in enumerate(new_ids) if d in grades), 0),
            }
        )
        if i % 50 == 0:
            log.info("已处理 %d/%d", i, len(queries))

    df = pd.DataFrame(rows)
    summary = {"n_queries": len(df), "depth": depth, "elapsed_s": round(time.time() - t0, 1), "metrics": {}}
    for name in MEASURES:
        old_v = df[f"old_{name}".replace("@", "@")]
        new_v = df[f"new_{name}".replace("@", "@")]
        diff, lo, hi = paired_bootstrap(new_v.tolist(), old_v.tolist(), seed=seed)
        summary["metrics"][name] = {
            "old": round(float(old_v.mean()), 4),
            "new": round(float(new_v.mean()), 4),
            "diff": round(diff, 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
        }
    summary["rank"] = {
        "old_median": float(df.old_rank.median()),
        "new_median": float(df.new_rank.median()),
        "old_hit10": int(df.old_rank.between(1, 10).sum()),
        "new_hit10": int(df.new_rank.between(1, 10).sum()),
        "new_hit100": int(df.new_rank.between(1, 100).sum()),
    }
    save_json(args.out, summary)

    print(f"\n## concept tie-break A/B（n={len(df)}）\n")
    print("| metric | old(无 tie-break) | new(BM25 tie-break) | diff [95% CI] |")
    print("|---|---|---|---|")
    for name, m in summary["metrics"].items():
        print(f"| {name} | {m['old']:.4f} | {m['new']:.4f} | {m['diff']:+.4f} [{m['ci_low']:+.4f}, {m['ci_high']:+.4f}] |")
    r = summary["rank"]
    print(f"\n金标名次中位：{r['old_median']:.0f} -> {r['new_median']:.0f}；"
          f"hit@10 {r['old_hit10']} -> {r['new_hit10']}；hit@100 {r['new_hit100']}")
    log.info("已写入 %s", args.out)


if __name__ == "__main__":
    main()
