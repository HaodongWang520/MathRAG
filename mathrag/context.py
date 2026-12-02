"""在线上下文与引用粗检（从 ``rag.py`` 抽出的稳定接口）。

把“取文档 → 拼编号资料 → 引用重叠检查”放在这里，最终链路
``59_chat_final.py`` 不必再依赖旧的 ``rag.run`` 管线。
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .utils import tokenize, truncate

CITATION_RE = re.compile(r"\[(\d+)\]")


def load_texts(path: Path, doc_ids: set[str]) -> dict[str, dict]:
    """只读需要展示的文档，避免把 300k 全量答案读进内存。"""
    import pyarrow.parquet as pq

    try:
        table = pq.read_table(
            path, columns=["doc_id", "title", "text"],
            filters=[("doc_id", "in", sorted(doc_ids))],
        )
        df = table.to_pandas()
    except Exception:
        df = pd.read_parquet(path, columns=["doc_id", "title", "text"])
        df = df[df["doc_id"].isin(doc_ids)]
    return {
        row.doc_id: {"title": str(row.title), "text": str(row.text)}
        for row in df.itertuples(index=False)
    }


def build_context(items: list[tuple[str, dict]], max_chars: int) -> tuple[str, list[str]]:
    """按相关顺序拼 ``[n]`` 资料，返回上下文与文档顺序。"""
    blocks, order = [], []
    used = 0
    for idx, (doc_id, doc) in enumerate(items, start=1):
        block = f"[{idx}] {doc['title']}\n{truncate(doc['text'], 1200)}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        order.append(doc_id)
        used += len(block)
    return "\n\n".join(blocks), order


def citation_support(answer: str, order: list[str], texts: dict[str, dict]) -> list[dict]:
    """粗粒度校验：含引用句子与被引段落的词重叠；只作筛查，不替代人工抽检。"""
    out = []
    sentences = re.split(r"(?<=[。！？.!?])\s+", answer)
    for sent in sentences:
        for num in CITATION_RE.findall(sent):
            idx = int(num) - 1
            if idx < 0 or idx >= len(order):
                out.append({"citation": int(num), "doc_id": None, "overlap": 0.0, "supported": False})
                continue
            doc_id = order[idx]
            a = set(tokenize(sent))
            b = set(tokenize(texts.get(doc_id, {}).get("text", "")))
            overlap = len(a & b) / max(1, len(a))
            out.append({
                "citation": int(num),
                "doc_id": doc_id,
                "overlap": round(overlap, 4),
                "supported": overlap >= 0.25,
            })
    return out
