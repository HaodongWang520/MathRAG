"""Graded relevance labels based on same-thread accepted answers.

The MSE dump stores one row per *answer*; the processed corpus keeps only
`doc_id/title/text/tags/split/n_chars`, so the per-answer `accepted` flag has
to be recovered from the raw dump by replaying the same hash key used in
`prepare_mse`:

    key = short_hash(clean_title.lower() + "||" + truncate(clean_body(answer), 4000).lower())

Grade scheme used by the evaluation/training scripts:

    2.0  the query's own gold answer
    1.0  another *accepted* answer to the same question (same title)
    0.0  everything else (including unaccepted sibling answers)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .data import clean_body
from .utils import get_logger, short_hash, truncate

log = get_logger("graded")

MAX_CHARS = 4000


def doc_key(title: str, text: str, max_chars: int = MAX_CHARS) -> str:
    """Replay the hash used by prepare_mse for a processed document."""
    title_c = clean_body(str(title or ""))
    body = truncate(clean_body(str(text or "")), max_chars)
    return short_hash(title_c.lower() + "||" + body.lower())


def build_doc_accepted(
    raw_dir: Path,
    docs: pd.DataFrame,
    cache_path: Path,
    force: bool = False,
    max_raw_rows: int | None = None,
) -> dict[str, bool]:
    """Return doc_id -> accepted, using a parquet cache when available."""
    if cache_path.exists() and not force:
        df = pd.read_parquet(cache_path)
        log.info("加载 accepted 缓存 %s (%d 条, %.1f%%)", cache_path.name, len(df), 100 * df["accepted"].mean())
        return dict(zip(df["doc_id"], df["accepted"].astype(bool)))

    raw_keys: set[str] = set()
    files = sorted(raw_dir.glob("math_stackexchange_*.parquet"))
    for path in files:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        seen = 0
        for batch in pf.iter_batches(batch_size=20000, columns=["title", "answer_body", "accepted"]):
            frame = batch.to_pandas()
            mask = frame["accepted"].fillna(False).astype(bool)
            for title, body in zip(frame.loc[mask, "title"], frame.loc[mask, "answer_body"]):
                raw_keys.add(doc_key(str(title), str(body)))
                seen += 1
                if max_raw_rows and seen >= max_raw_rows:
                    break
            if max_raw_rows and seen >= max_raw_rows:
                break
        log.info("%s: %d 个 accepted 答案", path.name, seen)

    accepted: dict[str, bool] = {}
    for doc_id, title, text in tqdm(
        zip(docs["doc_id"], docs["title"], docs["text"]), total=len(docs), desc="match accepted"
    ):
        accepted[str(doc_id)] = doc_key(title, text) in raw_keys

    frame = pd.DataFrame({"doc_id": list(accepted), "accepted": list(accepted.values())})
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache_path, index=False)
    log.info("accepted 匹配: %d/%d (%.1f%%) -> %s",
             int(frame["accepted"].sum()), len(frame), 100 * frame["accepted"].mean(), cache_path.name)
    return accepted


def build_grades(
    queries: pd.DataFrame,
    doc_title: dict[str, str],
    doc_accepted: dict[str, bool],
    scope: str = "accepted",
) -> dict[str, dict[str, float]]:
    """qid -> {doc_id: grade}; grade 2 for gold, 1 for same-title siblings.

    scope="accepted" only accepts answers flagged accepted in the raw dump;
    scope="all" treats every same-title answer as partially relevant.
    """
    by_title: dict[str, list[str]] = {}
    for doc_id, title in doc_title.items():
        if scope == "all" or doc_accepted.get(doc_id):
            by_title.setdefault(str(title).strip().lower(), []).append(doc_id)

    grades: dict[str, dict[str, float]] = {}
    for row in queries.itertuples(index=False):
        gold = [str(g) for g in row.gold]
        gmap = {doc: 2.0 for doc in gold}
        if gold:
            title = str(doc_title.get(gold[0], "")).strip().lower()
            for sib in by_title.get(title, []):
                if sib not in gmap:
                    gmap[sib] = 1.0
        grades[str(row.qid)] = gmap
    return grades


def grade_stats(grades: dict[str, dict[str, float]]) -> dict[str, float]:
    n1 = [sum(1 for v in g.values() if v >= 1.0) - sum(1 for v in g.values() if v >= 2.0) for g in grades.values()]
    return {
        "queries": len(grades),
        "with_sibling": sum(1 for x in n1 if x > 0),
        "sibling_share": float(sum(1 for x in n1 if x > 0) / max(1, len(n1))),
        "siblings_mean": float(sum(n1) / max(1, len(n1))),
        "siblings_max": int(max(n1) if n1 else 0),
    }
