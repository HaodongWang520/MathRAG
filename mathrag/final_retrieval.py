"""最终检索链路（29 维 GBDT + 微调 BGE）的在线实现。

对应离线实验：
  - 池：BM25 0.10 / sparse dense 0.30 / concept 1.50 / MiniLM 2.00，RRF，pool=1500
  - 特征：24 维基础 + 2 维 MiniLM 通道 + 3 维文档图 = 29 维
  - GBDT：HistGradientBoosting，dev 训练
  - 末级：BAAI/bge-reranker-base 微调版（diagnosis_out/models/bge_ft_mse）

用法见 scripts/59_chat_final.py。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from .bge_rerank import BgeReranker
from .config import Config
from .context import load_texts
from .minilm import MinilmIndex
from .rerank import FEATURES, FeatureBuilder
from .retrieve import Retriever
from .utils import get_logger

log = get_logger("final_retrieval")

FEATURES29 = FEATURES + [
    "minilm_rank_inv",
    "minilm_top100",
    "g_density",
    "g_consensus",
    "g_max_minilm",
]
POOL_WEIGHTS = {"bm25": 0.10, "dense": 0.30, "concept": 1.50}
W_MINI = 2.0
KMAX = 25
DEPTH = 4000
POOL = 1500


@dataclass
class RankResult:
    items: list[tuple[str, dict]]
    pool_size: int
    gbdt_top25: list[str]
    bge_order: list[str]
    gbdt_scores: dict[str, float]
    bge_scores: dict[str, float]


class FinalRanker:
    """加载一次，反复查询；模型与索引都常驻内存。"""

    def __init__(
        self,
        cfg: Config,
        model_path: str | Path = "artifacts/final_29d_gbdt.pkl",
        bge_model: str = "diagnosis_out/models/bge_ft_mse",
        threads: int = 0,
        load_bge: bool = True,
    ):
        self.cfg = cfg
        cfg.set("retrieve.weights", dict(POOL_WEIGHTS))
        cfg.set("rerank.pool_rrf_weights", dict(POOL_WEIGHTS))
        self.retriever = Retriever(cfg)
        self.builder = FeatureBuilder(cfg, self.retriever, depth=DEPTH, pool=POOL)
        self.builder.pool_extra_weight = W_MINI

        processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
        self.docs_path = processed / "docs.parquet"
        index_dir = processed / "index"
        self.minilm = MinilmIndex.load(index_dir)
        self.id2row = {d: i for i, d in enumerate(self.minilm.doc_ids)}

        bundle = joblib.load(model_path)
        if list(bundle.get("features", [])) != FEATURES29:
            raise RuntimeError(f"模型特征与 FEATURES29 不一致: {model_path}")
        self.model = bundle["model"]
        self.model_meta = {k: v for k, v in bundle.items() if k != "model"}

        self.bge = None
        if load_bge:
            self.bge = BgeReranker(str(bge_model), max_length=384, batch=8, threads=threads or None)
        self._mini_cache = None

    def _cached_mini(self, qid: str | None) -> list[tuple[str, float]] | None:
        """test qid 用离线缓存的 MiniLM 名次，保证与 0.9054 实验完全同池。

        任意新 query 没有缓存，只能走在线编码；两者会有轻微差异。
        """
        if not qid:
            return None
        if self._mini_cache is None:
            root = self.cfg.path("processed").parents[1]
            path = root / "diagnosis_out" / "pool_ablation" / "minilm_top1500_test.npz"
            if not path.exists():
                return None
            z = np.load(path, allow_pickle=True)
            self._mini_cache = ({q: i for i, q in enumerate(z["qids"].tolist())}, z["rows"])
        idx, rows = self._mini_cache
        i = idx.get(qid)
        if i is None:
            return None
        docs = self.minilm.doc_ids
        return [(docs[int(j)], 0.0) for j in rows[i]]

    # ------------------------------------------------------------------ #
    def rank(self, query: str, tags: list[str] | None = None, top_n: int = 5,
             use_bge: bool = True, qid: str | None = None) -> RankResult:
        tags = [str(t).strip().lower() for t in (tags or []) if str(t).strip()]
        mini = self._cached_mini(qid)
        if mini is None:
            mini = self.minilm.search(query, POOL)
            mini = sorted(mini, key=lambda kv: -kv[1])
        self.builder.pool_extra_run = lambda text, tg: mini

        row = _Row(query=query, tags=tags)
        X24, _, pool, _ = self.builder.build(row)
        if len(pool) == 0:
            return RankResult([], 0, [], [], {}, {})

        # 2 维 MiniLM 通道特征
        mrank = {d: i + 1 for i, (d, _) in enumerate(mini)}
        E2 = np.zeros((len(pool), 2), dtype=np.float32)
        for i, d in enumerate(pool):
            p = mrank.get(d, POOL + 1)
            E2[i, 0] = 1.0 / p
            E2[i, 1] = 1.0 if p <= 100 else 0.0

        # 3 维文档图特征：只在候选池内做 kNN，口径与 scripts/37 一致
        G3 = self._graph_feats(pool, X24, E2)

        X29 = np.hstack([X24, E2, G3]).astype(np.float32)
        scores = self.model.predict_proba(X29)[:, 1]
        order = np.argsort(-scores)[:KMAX]
        top25 = [pool[i] for i in order]
        gbdt_scores = {pool[i]: float(scores[i]) for i in order}

        texts = load_texts(self.docs_path, set(top25))
        items25 = [(d, texts[d]) for d in top25 if d in texts]
        bge_order, bge_scores = top25, {}
        if use_bge and self.bge is not None and items25:
            # 与微调训练口径一致：title + "\n" + text，截断 1500 字符
            bge_docs = [
                (str(doc.get("title", "")) + "\n" + str(doc.get("text", "")))[:1500]
                for _, doc in items25
            ]
            sc = self.bge.score(query, bge_docs)
            bge_scores = {items25[i][0]: float(sc[i]) for i in range(len(items25))}
            ord_idx = np.argsort(-sc)
            bge_order = [items25[i][0] for i in ord_idx]
            final = bge_order[:top_n]
        else:
            # 无 BGE 时按 GBDT 顺序截断
            final = top25[:top_n]

        final_items = [(d, texts[d]) for d in final if d in texts]
        return RankResult(
            items=final_items, pool_size=len(pool), gbdt_top25=top25,
            bge_order=bge_order, gbdt_scores=gbdt_scores, bge_scores=bge_scores,
        )

    def _graph_feats(self, pool: list[str], X24: np.ndarray, E2: np.ndarray) -> np.ndarray:
        G = np.zeros((len(pool), 3), dtype=np.float32)
        rows = np.array([self.id2row.get(d, -1) for d in pool], dtype=np.int64)
        valid = rows >= 0
        if valid.sum() < 3:
            return G
        idx = np.flatnonzero(valid)
        Ev = np.asarray(self.minilm.embeddings[rows[valid]], dtype=np.float32)
        S = Ev @ Ev.T
        np.fill_diagonal(S, -1.0)
        k = min(10, len(idx) - 1)
        nb = np.argpartition(-S, k, axis=1)[:, :k]
        sims = np.take_along_axis(S, nb, axis=1)
        fused = X24[idx, 7]
        minilm_inv = E2[idx, 0]
        G[idx, 0] = sims.mean(axis=1)
        G[idx, 1] = fused[nb].mean(axis=1)
        G[idx, 2] = minilm_inv[nb].max(axis=1)
        return G


class _Row:
    """FeatureBuilder.build 需要的轻量行对象。"""

    def __init__(self, query: str, tags: list[str]):
        self.text = query
        self.tags = tags
        self.gold: list[str] = []
        self.qid = "adhoc"
        self.qtype = "natural"
