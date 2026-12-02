"""级联重排的末级：BGE cross-encoder 精排。

用法（配合 GBDT 粗排）：

    rr = BgeReranker("BAAI/bge-reranker-base", max_length=384, batch=8)
    ids = rr.rerank(query_text, [(doc_id, doc_text), ...], top_n=5)

设计要点：
- 模型懒加载，未启用级联时不占内存；
- 调用方负责粗排（GBDT 只给出前 top_in 篇），本模块只做这几十对的精排；
- CPU 上是主要成本项，实测 bge-reranker-base @384 token 约 4.8 对/秒（16 核）。
"""
from __future__ import annotations

import numpy as np

from .utils import get_logger

log = get_logger("bge_rerank")

DOC_CHARS = 1500  # 单篇文档截断，避免超长答案把 token 预算吃满


class BgeReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", max_length: int = 384,
                 batch: int = 8, threads: int | None = None):
        self.model_name = model_name
        self.max_length = int(max_length)
        self.batch = int(batch)
        self._tok = None
        self._model = None
        self._torch = None
        if threads:
            import torch

            torch.set_num_threads(int(threads))

    def _ensure(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ImportError("启用 BGE 精排需要 transformers 与 torch") from exc
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()
        self._torch = torch
        log.info("BGE 精排模型已加载: %s (max_length=%d)", self.model_name, self.max_length)

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        """返回每篇文档与查询的相关性分数（logits，越大越相关）。"""
        if not docs:
            return np.zeros(0, dtype=np.float32)
        self._ensure()
        torch = self._torch
        chunks = []
        with torch.inference_mode():
            for st in range(0, len(docs), self.batch):
                part = docs[st : st + self.batch]
                enc = self._tok(
                    [query] * len(part), part, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                chunks.append(self._model(**enc).logits.view(-1).float().numpy())
        return np.concatenate(chunks)

    def rerank(self, query: str, items: list[tuple[str, str]], top_n: int = 5) -> list[str]:
        """items 为 [(doc_id, text)]，返回按 BGE 分数降序的前 top_n 个 doc_id。"""
        if not items:
            return []
        sc = self.score(query, [str(t or "")[:DOC_CHARS] for _, t in items])
        order = np.argsort(-sc)[: int(top_n)]
        return [items[i][0] for i in order]
