from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import Config
from .utils import get_logger, save_json

log = get_logger("concepts")

# 这些标签是提问元信息，不是数学概念，进图只会制造噪声
DEFAULT_STOP_TAGS = {
    "soft-question", "proof-writing", "reference-request", "notation", "terminology",
    "education", "self-learning", "problem-solving", "big-list", "site-policy",
    "asking-for-help", "community", "meta", "faq", "book-recommendation",
    "online-resources", "math-software", "article-writing", "discussion",
    "music-theory", "music",
}


def _tag_list(tags) -> list[str]:
    """parquet 读回来可能是 numpy array / None，统一成字符串列表。"""
    if tags is None:
        return []
    if hasattr(tags, "tolist"):
        tags = tags.tolist()
    if not isinstance(tags, (list, tuple, set)):
        return []
    return [str(t).strip().lower() for t in tags if str(t).strip()]


class ConceptExtractor:
    """基于受控词表的概念识别器：词表来自标签，正文做短语匹配。"""

    def __init__(self, vocab: dict):
        self.concepts: list[str] = list(vocab["concepts"])
        self.variants: dict[str, list[str]] = vocab["variants"]
        self.slug2concept: dict[str, str] = vocab.get("slug2concept", {})
        self.variant2concept: dict[str, str] = {}
        for concept, vs in self.variants.items():
            for v in vs:
                self.variant2concept[v] = concept
        if self.variant2concept:
            alternatives = "|".join(
                re.escape(v) for v in sorted(self.variant2concept, key=len, reverse=True)
            )
            self.regex = re.compile(rf"(?<![A-Za-z])({alternatives})(?![A-Za-z])", re.I)
        else:
            self.regex = None

    def from_text(self, text: str) -> set[str]:
        if self.regex is None:
            return set()
        found = set()
        for match in self.regex.finditer(str(text or "")):
            concept = self.variant2concept.get(match.group(1).lower())
            if concept:
                found.add(concept)
        return found

    def from_tags(self, tags) -> set[str]:
        found = set()
        for tag in _tag_list(tags):
            if tag in self.slug2concept:
                found.add(self.slug2concept[tag])
            else:
                concept = self.variant2concept.get(tag.replace("-", " "))
                if concept:
                    found.add(concept)
        return found


def build_vocab(docs: pd.DataFrame, min_count: int, max_concepts: int,
                stop_tags: set[str] | None = None) -> dict:
    stop_tags = stop_tags if stop_tags is not None else DEFAULT_STOP_TAGS
    counter: Counter = Counter()
    for tags in docs["tags"].tolist():
        for tag in set(_tag_list(tags)):
            if tag and tag not in stop_tags:
                counter[tag] += 1

    items = [(t, c) for t, c in counter.items() if c >= min_count]
    items.sort(key=lambda x: (-x[1], x[0]))
    items = items[:max_concepts]

    concepts: list[str] = []
    variants: dict[str, list[str]] = {}
    slug2concept: dict[str, str] = {}
    for slug, _ in items:
        phrase = re.sub(r"\s+", " ", slug.replace("-", " ").replace("_", " ")).strip().lower()
        if not phrase or phrase in variants:
            continue
        vs = {phrase}
        if phrase.endswith("s"):
            vs.add(phrase[:-1])
        else:
            vs.add(phrase + "s")
        vs = {v for v in vs if len(v) >= 3}
        if not vs:
            continue
        variants[phrase] = sorted(vs)
        slug2concept[slug] = phrase
        concepts.append(phrase)

    return {"concepts": concepts, "variants": variants, "slug2concept": slug2concept}


def run(cfg: Config) -> dict:
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    docs = pd.read_parquet(processed / "docs.parquet")
    log.info("载入文档 %d 条", len(docs))

    vocab = build_vocab(
        docs,
        min_count=int(cfg.get("concepts.min_tag_count", 15)),
        max_concepts=int(cfg.get("concepts.max_concepts", 500)),
        stop_tags=set(cfg.get("concepts.stop_tags", []) or []) | DEFAULT_STOP_TAGS,
    )
    save_json(processed / "vocab.json", vocab)
    log.info("概念词表大小: %d", len(vocab["concepts"]))

    extractor = ConceptExtractor(vocab)
    text_conf = float(cfg.get("concepts.text_confidence", 0.6))

    doc_ids: list[str] = []
    concept_ids: list[str] = []
    sources: list[str] = []
    confidences: list[float] = []
    covered = 0

    for doc_id, text, tags in zip(docs["doc_id"].tolist(), docs["text"].tolist(), docs["tags"].tolist()):
        row: dict[str, tuple[str, float]] = {}
        for c in extractor.from_tags(tags):
            row[c] = ("tag", 1.0)
        for c in extractor.from_text(text):
            if c not in row:
                row[c] = ("text", text_conf)
        if row:
            covered += 1
        for concept, (src, conf) in row.items():
            doc_ids.append(doc_id)
            concept_ids.append(concept)
            sources.append(src)
            confidences.append(conf)

    df = pd.DataFrame(
        {"doc_id": doc_ids, "concept": concept_ids, "source": sources, "confidence": confidences}
    )
    df.to_parquet(processed / "concepts.parquet", index=False)

    per_doc = df.groupby("doc_id").size() if len(df) else pd.Series(dtype=int)
    stats = {
        "n_concepts": len(vocab["concepts"]),
        "n_doc_concept_pairs": int(len(df)),
        "avg_concepts_per_doc": float(per_doc.mean()) if len(per_doc) else 0.0,
        "coverage": covered / max(1, len(docs)),
        "source_dist": df["source"].value_counts().to_dict() if len(df) else {},
    }
    save_json(processed / "concept_stats.json", stats)
    log.info(
        "概念标注完成: %d 条边, 平均 %.2f 概念/文档, 覆盖率 %.2f",
        stats["n_doc_concept_pairs"], stats["avg_concepts_per_doc"], stats["coverage"],
    )
    return stats


def export_annotation(cfg: Config, n: int = 100) -> Path:
    """导出人工校验样本：填写 correct / missing 两列后再运行 03b 计算 P/R。"""
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    vocab_path = processed / "vocab.json"
    queries = pd.read_parquet(processed / "queries_test.parquet")
    import json

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    extractor = ConceptExtractor(vocab)

    sample = queries.sample(n=min(n, len(queries)), random_state=int(cfg.get("seed", 42)))
    rows = []
    for _, row in sample.iterrows():
        found = extractor.from_tags(row["tags"]) | extractor.from_text(row["text"])
        rows.append(
            {
                "qid": row["qid"],
                "text": row["text"][:300].replace("\n", " "),
                "extracted": "|".join(sorted(found)),
                "correct": "",   # 人工填：抽对的，用 | 分隔
                "missing": "",   # 人工填：漏掉的，用 | 分隔
            }
        )
    out = processed / "annotation_sample.csv"
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    log.info("已导出 %d 条到 %s", len(rows), out)
    return out


def score_annotation(path: str | Path) -> dict:
    df = pd.read_csv(path, dtype=str).fillna("")
    precisions, recalls = [], []
    for _, row in df.iterrows():
        extracted = [x for x in row.get("extracted", "").split("|") if x]
        correct = [x for x in row.get("correct", "").split("|") if x]
        missing = [x for x in row.get("missing", "").split("|") if x]
        if not row.get("correct") and not row.get("missing"):
            continue  # 未标注的行跳过
        precisions.append(len(correct) / max(1, len(extracted)))
        recalls.append(len(correct) / max(1, len(correct) + len(missing)))
    stats = {
        "n_labeled": len(precisions),
        "precision": sum(precisions) / max(1, len(precisions)),
        "recall": sum(recalls) / max(1, len(recalls)),
    }
    stats["f1"] = (
        2 * stats["precision"] * stats["recall"] / max(1e-9, stats["precision"] + stats["recall"])
    )
    return stats
