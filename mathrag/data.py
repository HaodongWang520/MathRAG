from __future__ import annotations

import json
import re
import html
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from tqdm import tqdm

from .config import Config
from .utils import get_logger, save_json, short_hash, strip_html, truncate, query_type, WS_RE

log = get_logger("data")

MSE_BASE = "https://hf-mirror.com/datasets/glopezas/math_stackexchange_qa/resolve/main"
MSE_FILES = [
    "math_stackexchange_train.parquet",
    "math_stackexchange_val.parquet",
    "math_stackexchange_test.parquet",
]

PW_BASE = "https://hf-mirror.com/datasets/hcju/proofwikiqa/resolve/main"
PW_FILES = [
    ("corpus.jsonl", "corpus.jsonl"),
    ("queries.jsonl", "queries.jsonl"),
    ("qrels/test.jsonl", "qrels/test.jsonl"),
]

FALLBACK_HOSTS = {
    "https://hf-mirror.com": "https://huggingface.co",
}


# --------------------------------------------------------------------------- #
# 下载
# --------------------------------------------------------------------------- #
def _remote_size(url: str, timeout: int = 30) -> int | None:
    try:
        resp = requests.head(url, allow_redirects=True, timeout=timeout)
        if resp.ok and "content-length" in resp.headers:
            return int(resp.headers["content-length"])
    except Exception:
        return None
    return None


def _download_one(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    pos = dest.stat().st_size if dest.exists() and not force else 0
    headers = {"Range": f"bytes={pos}-"} if pos > 0 else {}
    with requests.get(url, headers=headers, stream=True, timeout=90) as resp:
        if resp.status_code == 416:  # 已经下完
            log.info("已存在且完整: %s", dest.name)
            return
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"下载失败 {resp.status_code}: {url}")
        mode = "ab" if resp.status_code == 206 and pos > 0 else "wb"
        if mode == "wb":
            pos = 0
        total = int(resp.headers.get("content-length", 0)) + pos
        desc = dest.name
        with open(dest, mode) as f, tqdm(
            total=total, initial=pos, unit="B", unit_scale=True, desc=desc, leave=False
        ) as bar:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def download_all(cfg: Config, force: bool = False, only: str | None = None) -> None:
    raw = cfg.path("raw")
    targets: list[tuple[str, Path]] = []

    if only in (None, "mse"):
        for name in MSE_FILES:
            targets.append((f"{MSE_BASE}/{name}", raw / "mse" / name))
    if only in (None, "proofwiki"):
        for remote, local in PW_FILES:
            targets.append((f"{PW_BASE}/{remote}", raw / "proofwiki" / local))

    for url, dest in targets:
        if dest.exists() and dest.stat().st_size > 0 and not force:
            expected = _remote_size(url)
            if expected is not None and dest.stat().st_size == expected:
                log.info("跳过（完整）: %s", dest.name)
                continue
        try:
            _download_one(url, dest, force=force)
        except Exception as exc:  # 换官方源再试一次
            log.warning("镜像失败（%s），尝试官方源: %s", exc, url)
            alt = url
            for mirror, official in FALLBACK_HOSTS.items():
                alt = alt.replace(mirror, official)
            _download_one(alt, dest, force=force)
        log.info("完成: %s (%.1f MB)", dest, dest.stat().st_size / 1e6)


# --------------------------------------------------------------------------- #
# 通用解析工具
# --------------------------------------------------------------------------- #
def _pick(names: list[str], candidates: list[str] | str) -> str | None:
    if isinstance(candidates, str):
        candidates = [candidates]
    for cand in candidates:
        if cand in names:
            return cand
    return None


def _parse_tags(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        items = [str(x).strip().lower() for x in value]
        return [x for x in items if x]
    text = str(value)
    inside = re.findall(r"<([^<>]+)>", text)
    if inside:
        return [x.strip().lower() for x in inside if x.strip()]
    for sep in ("|", ",", ";"):
        if sep in text:
            return [x.strip().lower() for x in text.split(sep) if x.strip()]
    return [text.strip().lower()] if text.strip() else []


def clean_body(text: str) -> str:
    """保留段落结构地去掉 HTML，公式原样保留。"""
    text = str(text or "")
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", text)
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)
    text = html.unescape(text)
    lines = [WS_RE.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def _iter_parquet(path: Path, columns: list[str], batch_size: int = 50000) -> Iterator[pd.DataFrame]:
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()


def _schema_names(path: Path) -> list[str]:
    return list(pq.read_schema(path).names)


# --------------------------------------------------------------------------- #
# MSE
# --------------------------------------------------------------------------- #
def prepare_mse(cfg: Config) -> pd.DataFrame:
    import random

    raw = cfg.path("raw") / cfg.get("dataset.mse.dir", "mse")
    out = cfg.path("processed") / "mse"
    out.mkdir(parents=True, exist_ok=True)

    query_split = cfg.get("dataset.mse.query_split", "test")
    dev_split = cfg.get("dataset.mse.dev_split", "val")
    splits: list[str] = list(cfg.get("dataset.mse.splits", ["train", "val", dev_split, query_split]))
    # 顺序很关键：先处理承载查询的 split，保证它们的金标文档一定在索引里
    ordered = [query_split, dev_split] + [s for s in splits if s not in (query_split, dev_split)]

    col_cfg = cfg.get("dataset.mse.columns", {})
    include_title = bool(cfg.get("dataset.mse.include_title", True))
    doc_field = cfg.get("dataset.mse.doc_field", "answer")
    max_docs = int(cfg.get("dataset.mse.max_docs", 150000))
    max_query = int(cfg.get("dataset.mse.max_query", 2000))
    max_dev = int(cfg.get("dataset.mse.max_dev_query", 1000))
    min_chars = int(cfg.get("dataset.mse.min_chars", 60))
    max_chars = int(cfg.get("dataset.mse.max_chars", 4000))
    seed = int(cfg.get("seed", 42))

    docs: list[dict] = []
    queries: list[dict] = []
    seen: dict[str, str] = {}  # 去重键 -> doc_id
    tag_counter: dict[str, int] = {}

    for split in ordered:
        path = raw / f"math_stackexchange_{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"缺少数据文件: {path}，请先运行 01_download.py")
        names = _schema_names(path)
        c_title = _pick(names, col_cfg.get("title", ["title"]))
        c_q = _pick(names, col_cfg.get("question", ["question_body"]))
        c_a = _pick(names, col_cfg.get("answer", ["answer_body"]))
        c_tags = _pick(names, col_cfg.get("tags", ["tags"]))
        c_acc = _pick(names, col_cfg.get("accepted", ["accepted"]))
        if c_a is None or c_q is None:
            raise KeyError(f"无法在 {path.name} 中识别问题/答案列，实际列: {names}")

        need = [c for c in (c_title, c_q, c_a, c_tags, c_acc) if c]
        is_query_split = split in (query_split, dev_split)
        log.info("处理 %s（列: %s）", path.name, need)

        # 查询 split 只按固定步长抽样，避免把 32 万行全建成文档
        n_rows = int(pq.ParquetFile(path).metadata.num_rows)
        if split == query_split:
            query_limit = max_query * 2
        elif split == dev_split:
            query_limit = max_dev * 2
        else:
            query_limit = 0
        stride = max(1, n_rows // query_limit) if query_limit else 1
        kept_queries = 0
        row_base = 0
        stop_split = False

        for batch in _iter_parquet(path, need):
            titles = batch[c_title].fillna("").astype(str).tolist() if c_title else [""] * len(batch)
            qbodies = batch[c_q].fillna("").astype(str).tolist()
            abodies = batch[c_a].fillna("").astype(str).tolist()
            tags_col = _parse_tags_list(batch[c_tags].tolist()) if c_tags else [[] for _ in range(len(batch))]
            accepted = batch[c_acc].fillna(False).astype(bool).tolist() if c_acc else [False] * len(batch)

            for j, (title, qbody, abody, tags, acc) in enumerate(
                zip(titles, qbodies, abodies, tags_col, accepted)
            ):
                if stride > 1 and (row_base + j) % stride != 0:
                    continue

                title_c = clean_body(title)
                q_c = clean_body(qbody)
                a_c = clean_body(abody)

                if doc_field == "answer":
                    body = a_c
                elif doc_field == "question":
                    body = q_c
                else:
                    body = (q_c + "\n" + a_c).strip()
                if not body or len(body) < min_chars:
                    continue

                text = f"{title_c}\n{body}".strip() if include_title and title_c else body
                text = truncate(text, max_chars)

                key = short_hash(title_c.lower() + "||" + text.lower())
                if key in seen:
                    doc_id = seen[key]
                else:
                    doc_id = f"d{len(docs) + 1:07d}"
                    seen[key] = doc_id
                    docs.append(
                        {
                            "doc_id": doc_id,
                            "title": title_c,
                            "text": text,
                            "tags": tags,
                            "split": split,
                            "n_chars": len(text),
                        }
                    )
                    for tag in tags:
                        tag_counter[tag] = tag_counter.get(tag, 0) + 1

                if is_query_split:
                    qtext = f"{title_c}\n{q_c}".strip()
                    if len(qtext) < 10:
                        continue
                    queries.append(
                        {
                            "qid": f"q{len(queries) + 1:07d}",
                            "text": qtext,
                            "gold": [doc_id],
                            "gold_grades": [1.0],
                            "tags": tags,
                            "split": split,
                            "qtype": query_type(qtext),
                            "accepted": bool(acc),
                        }
                    )
                    kept_queries += 1
                    if query_limit and kept_queries >= query_limit:
                        stop_split = True
                        break

            row_base += len(batch)
            if stop_split:
                break
            if not is_query_split and len(docs) >= max_docs * 1.2:
                break
        if not is_query_split and len(docs) >= max_docs * 1.2:
            log.info("已达文档上限，停止读取 %s", split)
            break

    # 下采样文档，但查询金标必须保留
    if len(docs) > max_docs:
        gold_ids = {g for q in queries for g in q["gold"]}
        must_keep = [d for d in docs if d["doc_id"] in gold_ids]
        rest = [d for d in docs if d["doc_id"] not in gold_ids]
        budget = max(0, max_docs - len(must_keep))
        rng = random.Random(seed)
        if len(rest) > budget:
            rest = rng.sample(rest, budget)
        docs = must_keep + rest
        doc_ids = {d["doc_id"] for d in docs}
        queries = [q for q in queries if q["gold"][0] in doc_ids]
        log.info("下采样后文档数: %d，查询数: %d", len(docs), len(queries))

    docs_df = pd.DataFrame(docs)
    q_df = pd.DataFrame(queries)

    rng = random.Random(seed)
    test_df = q_df[q_df["split"] == query_split]
    dev_df = q_df[q_df["split"] == dev_split]
    if len(test_df) > max_query:
        test_df = test_df.sample(n=max_query, random_state=seed)
    if len(dev_df) > max_dev:
        dev_df = dev_df.sample(n=max_dev, random_state=seed)

    docs_df.to_parquet(out / "docs.parquet", index=False)
    test_df.reset_index(drop=True).to_parquet(out / "queries_test.parquet", index=False)
    dev_df.reset_index(drop=True).to_parquet(out / "queries_dev.parquet", index=False)

    stats = {
        "dataset": "mse",
        "n_docs": int(len(docs_df)),
        "n_docs_by_split": {k: int(v) for k, v in docs_df["split"].value_counts().items()},
        "n_queries_test": int(len(test_df)),
        "n_queries_dev": int(len(dev_df)),
        "avg_chars": float(docs_df["n_chars"].mean()) if len(docs_df) else 0.0,
        "n_unique_tags": len(tag_counter),
        "top_tags": sorted(tag_counter.items(), key=lambda x: -x[1])[:30],
        "qtype_dist": test_df["qtype"].value_counts().to_dict() if len(test_df) else {},
    }
    save_json(out / "stats.json", stats)
    log.info("已写入 %s", out)
    log.info(
        "文档 %d / test 查询 %d / dev 查询 %d / 平均长度 %.0f 字符",
        stats["n_docs"], stats["n_queries_test"], stats["n_queries_dev"], stats["avg_chars"],
    )
    return docs_df


def _parse_tags_list(values: list) -> list[list[str]]:
    if len(values) == 0:
        return []
    first = values[0]
    if isinstance(first, str):
        # 有些导出把标签写成 "['a', 'b']" 这种字符串
        text = first.strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text.replace("'", '"'))
                if isinstance(parsed, list):
                    return [_parse_tags(v) for v in values]
            except Exception:
                pass
    return [_parse_tags(v) for v in values]


# --------------------------------------------------------------------------- #
# ProofWikiQA
# --------------------------------------------------------------------------- #
def prepare_proofwiki(cfg: Config) -> pd.DataFrame:
    raw = cfg.path("raw") / cfg.get("dataset.proofwiki.dir", "proofwiki")
    out = cfg.path("processed") / "proofwiki"
    out.mkdir(parents=True, exist_ok=True)

    corpus_path = raw / "corpus.jsonl"
    queries_path = raw / "queries.jsonl"
    qrels_path = raw / "qrels" / "test.jsonl"
    for p in (corpus_path, queries_path, qrels_path):
        if not p.exists():
            raise FileNotFoundError(f"缺少数据文件: {p}，请先运行 01_download.py")

    max_chars = int(cfg.get("dataset.proofwiki.max_chars", 4000))
    max_query = int(cfg.get("dataset.proofwiki.max_query", 1000))
    seed = int(cfg.get("seed", 42))

    docs: list[dict] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = str(row.get("_id") or row.get("id") or len(docs))
            title = str(row.get("title", "") or "")
            text = str(row.get("text", "") or "")
            full = truncate(f"{title}\n{text}".strip(), max_chars)
            docs.append({"doc_id": doc_id, "title": title, "text": full, "tags": [], "split": "corpus", "n_chars": len(full)})

    qrels: dict[str, list[tuple[str, float]]] = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row.get("query-id", row.get("query_id")))
            did = str(row.get("corpus-id", row.get("corpus_id")))
            grade = float(row.get("score", 1.0))
            qrels.setdefault(qid, []).append((did, grade))

    valid_docs = {d["doc_id"] for d in docs}
    rows: list[dict] = []
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            qid = str(row.get("_id") or row.get("id"))
            text = str(row.get("text", "") or "")
            golds = [(d, g) for d, g in qrels.get(qid, []) if d in valid_docs]
            if not golds or not text:
                continue
            rows.append(
                {
                    "qid": qid,
                    "text": text,
                    "gold": [d for d, _ in golds],
                    "gold_grades": [g for _, g in golds],
                    "tags": [],
                    "split": "dev" if int(short_hash(qid, 8), 16) % 5 == 0 else "test",
                    "qtype": query_type(text),
                    "accepted": True,
                }
            )

    q_df = pd.DataFrame(rows)
    docs_df = pd.DataFrame(docs)
    if len(q_df) > max_query:
        q_df = q_df.groupby("split", group_keys=False).head(max_query)

    q_df[q_df["split"] == "test"].to_parquet(out / "queries_test.parquet", index=False)
    q_df[q_df["split"] == "dev"].to_parquet(out / "queries_dev.parquet", index=False)
    docs_df.to_parquet(out / "docs.parquet", index=False)

    stats = {
        "dataset": "proofwiki",
        "n_docs": int(len(docs_df)),
        "n_queries_test": int((q_df["split"] == "test").sum()),
        "n_queries_dev": int((q_df["split"] == "dev").sum()),
        "avg_chars": float(docs_df["n_chars"].mean()),
        "qtype_dist": q_df["qtype"].value_counts().to_dict() if len(q_df) else {},
    }
    save_json(out / "stats.json", stats)
    log.info("已写入 %s（%d 文档 / %d test 查询）", out, stats["n_docs"], stats["n_queries_test"])
    return docs_df


def prepare(cfg: Config) -> pd.DataFrame:
    name = cfg.get("dataset.name", "mse")
    if name == "mse":
        return prepare_mse(cfg)
    if name == "proofwiki":
        return prepare_proofwiki(cfg)
    raise ValueError(f"未知数据集: {name}")
