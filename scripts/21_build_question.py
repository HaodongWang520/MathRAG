"""步骤 21：把"问题字段"回填到文档，并建一个 question+answer 的 BM25 融合索引。

背景：processed/docs.parquet 只存了答案正文（doc_field=answer、include_title=false），
但原始数据里每条答案都带 title/question_body。查询是 title+question_body，
文档却没有对应的问题信息，导致词汇匹配只能靠答案正文。

本脚本做两件事：
1. 用与 02_prepare 完全相同的 key（title||answer 的 short_hash）把 raw 行的
   question_body 对回 doc_id，缓存 data/processed/mse/doc_question.parquet；
2. 用 question + "\\n" + answer 建 BM25 索引 index/bm25_question.pkl（其余索引不动），
   供 Retriever 通过 retrieve.bm25_file=bm25_question.pkl 切换，做"融合模式 vs 原模式"消融。

用法：
    python scripts/21_build_question.py
    python scripts/21_build_question.py --force
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from mathrag.config import Config  # noqa: E402
from mathrag.data import clean_body  # noqa: E402
from mathrag.index import BM25Index  # noqa: E402
from mathrag.utils import get_logger, save_json, short_hash, truncate  # noqa: E402

log = get_logger("21_build_question")


def _pick(names: list[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in names:
            return c
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--force", action="store_true", help="覆盖已有 doc_question.parquet 与索引")
    parser.add_argument("--max-chars", type=int, default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    dataset = cfg.get("dataset.name", "mse")
    processed = cfg.path("processed") / dataset
    raw = cfg.path("raw") / cfg.get("dataset.mse.dir", "mse")
    index_dir = processed / "index"
    max_chars = int(args.max_chars or cfg.get("dataset.mse.max_chars", 4000))

    qpath = processed / "doc_question.parquet"
    bpath = index_dir / "bm25_question.pkl"
    if qpath.exists() and bpath.exists() and not args.force:
        log.info("已存在 %s 与 %s，跳过（--force 可重建）", qpath.name, bpath.name)
        return

    docs = pd.read_parquet(processed / "docs.parquet", columns=["doc_id", "title", "text", "n_chars"])
    doc_ids = docs["doc_id"].tolist()
    titles = docs["title"].tolist()
    texts = docs["text"].tolist()
    log.info("文档 %d 条，唯一标题 %d 个", len(docs), len(set(titles)))

    title_set = set(titles)
    key2doc: dict[str, str] = {}
    for doc_id, title, text in zip(doc_ids, titles, texts):
        key2doc[short_hash(str(title).lower() + "||" + str(text).lower())] = doc_id

    question: dict[str, str] = {}
    has_body: dict[str, bool] = {}
    seen_q: dict[str, str] = {}  # 标题 -> 第一个 question_body，用于统计冲突
    conflicts = 0

    col_cfg = cfg.get("dataset.mse.columns", {})
    for split in ["train", "val", "test"]:
        path = raw / f"math_stackexchange_{split}.parquet"
        if not path.exists():
            log.warning("缺少 %s，跳过", path.name)
            continue
        names = list(pq.read_schema(path).names)
        c_title = _pick(names, col_cfg.get("title", ["title"]))
        c_q = _pick(names, col_cfg.get("question", ["question_body", "question"]))
        c_a = _pick(names, col_cfg.get("answer", ["answer_body", "answer"]))
        if not (c_title and c_q and c_a):
            log.warning("%s 列不全（%s），跳过", path.name, names)
            continue

        n_rows = 0
        n_title_hit = 0
        n_key_hit = 0
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=20000, columns=[c_title, c_q, c_a]
        ):
            tb = batch.column(0).to_pylist()
            qb = batch.column(1).to_pylist()
            ab = batch.column(2).to_pylist()
            n_rows += len(tb)
            for raw_title, raw_q, raw_a in zip(tb, qb, ab):
                title_c = clean_body(raw_title)
                if title_c not in title_set:
                    continue
                n_title_hit += 1
                body = truncate(clean_body(raw_a) if raw_a is not None else "", max_chars)
                key = short_hash(title_c.lower() + "||" + body.lower())
                doc_id = key2doc.get(key)
                if not doc_id:
                    continue
                n_key_hit += 1
                q_c = truncate(clean_body(raw_q) if raw_q is not None else "", max_chars)
                qtext = f"{title_c}\n{q_c}".strip() if q_c else title_c
                prev = seen_q.get(title_c)
                if prev is not None and prev != q_c:
                    conflicts += 1
                else:
                    seen_q.setdefault(title_c, q_c)
                if doc_id not in question:
                    question[doc_id] = qtext
                    has_body[doc_id] = bool(q_c)
        log.info(
            "%s: 原始 %d 行，标题命中 %d，key 命中 %d",
            split, n_rows, n_title_hit, n_key_hit,
        )

    # 未命中的文档退化为标题
    for doc_id, title in zip(doc_ids, titles):
        if doc_id not in question:
            question[doc_id] = title
            has_body[doc_id] = False

    qdf = pd.DataFrame(
        {
            "doc_id": doc_ids,
            "question": [question[d] for d in doc_ids],
            "has_body": [has_body.get(d, False) for d in doc_ids],
        }
    )
    qdf.to_parquet(qpath, index=False)
    log.info(
        "doc_question: %d 条，含 question_body %d（%.1f%%），标题-问题冲突 %d",
        len(qdf), int(qdf["has_body"].sum()), 100.0 * qdf["has_body"].mean(), conflicts,
    )

    # 融合索引：question + "\n" + answer
    merged = [
        (str(q) + "\n" + str(t)).strip()
        for q, t in zip(qdf["question"].tolist(), texts)
    ]
    bm25 = BM25Index(
        k1=float(cfg.get("index.bm25.k1", 1.2)),
        b=float(cfg.get("index.bm25.b", 0.75)),
        max_features=int(cfg.get("index.bm25.max_features", 200000)),
        min_df=int(cfg.get("index.bm25.min_df", 3)),
    )
    bm25.fit(merged, doc_ids)
    index_dir.mkdir(parents=True, exist_ok=True)
    bm25.save(bpath)
    save_json(
        processed / "doc_question_stats.json",
        {
            "n_docs": len(qdf),
            "has_body": int(qdf["has_body"].sum()),
            "has_body_rate": float(qdf["has_body"].mean()),
            "title_question_conflicts": conflicts,
            "index": str(bpath.relative_to(ROOT)),
        },
    )
    log.info("已写 %s 与 %s", qpath, bpath)


if __name__ == "__main__":
    main()
