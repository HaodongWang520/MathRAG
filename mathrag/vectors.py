"""文档向量读取（MiniLM 稠密索引），供兴趣画像做质心聚合。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class DocVectors:
    """只读的 doc_id → 单位向量 映射；用 memmap 避免把 439 MB 全读进内存。"""

    def __init__(self, npy_path: str | Path, ids_path: str | Path, normalize: bool = True):
        self.mat = np.load(Path(npy_path), mmap_mode="r")
        self.ids = json.loads(Path(ids_path).read_text(encoding="utf-8"))
        self.index = {str(d): i for i, d in enumerate(self.ids)}
        self.dim = int(self.mat.shape[1])
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.ids)

    def get(self, doc_id: str) -> np.ndarray | None:
        i = self.index.get(str(doc_id))
        if i is None:
            return None
        v = np.asarray(self.mat[i], dtype=np.float32).copy()
        if self.normalize:
            n = float(np.linalg.norm(v)) + 1e-12
            v = v / n
        return v

    def get_many(self, doc_ids: list[str]) -> tuple[np.ndarray, list[str]]:
        vecs, kept = [], []
        for d in doc_ids:
            v = self.get(d)
            if v is not None:
                vecs.append(v)
                kept.append(d)
        if not vecs:
            return np.zeros((0, self.dim), dtype=np.float32), []
        return np.stack(vecs), kept

    def many(self, doc_ids: list[str]) -> dict[str, np.ndarray]:
        """按 doc_id 批量取向量；缺失的 id 直接跳过。"""
        return {str(d): v for d in doc_ids if (v := self.get(d)) is not None}


def encode_texts(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 batch_size: int = 64) -> np.ndarray:
    """把文本（如用户 Bio）编码成与文档同一空间的单位向量。"""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)
