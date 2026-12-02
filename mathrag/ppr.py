from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .utils import get_logger

log = get_logger("ppr")


class ConceptPPR:
    """概念图上的 Personalized PageRank。

    图来自 graph.py 产出的 neighbors.json（PMI 加权、无向），
    以查询概念为种子做重启随机游走，得到全图 500 个概念的稳态分布。
    文档得分 = 文档概念分布与 PPR 分布的加权重叠，比重排里的硬扩展柔和。
    """

    def __init__(self, concepts: list[str], adjacency: sparse.csr_matrix,
                 alpha: float = 0.85, iters: int = 30):
        self.concepts = concepts
        self.index = {c: i for i, c in enumerate(concepts)}
        self.alpha = alpha
        self.iters = iters
        # 列随机：M[i, j] = W[i, j] / deg[j]，质量从 j 流向 i
        deg = np.asarray(adjacency.sum(axis=0)).ravel()
        deg[deg <= 0] = 1.0
        self.M = adjacency.multiply(1.0 / deg).tocsr()

    @classmethod
    def load(cls, path: Path, alpha: float = 0.85, iters: int = 30) -> "ConceptPPR | None":
        if not path.exists():
            log.warning("缺少概念图 %s，跳过 PPR 特征", path)
            return None
        neighbors = json.loads(path.read_text(encoding="utf-8"))
        concepts = sorted(neighbors)
        idx = {c: i for i, c in enumerate(concepts)}
        rows, cols, vals = [], [], []
        for u, nbrs in neighbors.items():
            for v, w in nbrs:
                if v in idx and w > 0:
                    rows.append(idx[u])
                    cols.append(idx[v])
                    vals.append(float(w))
        n = len(concepts)
        W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
        W = W.maximum(W.T)
        log.info("PPR 图: %d 概念, %d 边", n, int((W > 0).sum() // 2))
        return cls(concepts, W, alpha, iters)

    def scores(self, seeds: dict[str, float]) -> np.ndarray:
        n = len(self.concepts)
        s = np.zeros(n, dtype=np.float32)
        for c, w in seeds.items():
            i = self.index.get(c)
            if i is not None and w > 0:
                s[i] += float(w)
        total = float(s.sum())
        if total <= 0:
            return np.zeros(n, dtype=np.float32)
        s /= total
        r = s.copy()
        for _ in range(self.iters):
            r = (1.0 - self.alpha) * s + self.alpha * (self.M @ r)
        return r
