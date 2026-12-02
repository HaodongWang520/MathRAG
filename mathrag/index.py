from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import Config
from .utils import get_logger, save_json, tokenize

log = get_logger("index")


def _topk(scores: np.ndarray, k: int) -> np.ndarray:
    n = len(scores)
    if n == 0:
        return np.array([], dtype=int)
    k = min(k, n)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part])]


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75, max_features: int = 200000, min_df: int = 3):
        self.k1 = k1
        self.b = b
        self.max_features = max_features
        self.min_df = min_df
        self.vectorizer: CountVectorizer | None = None
        self.matrix: sparse.csr_matrix | None = None
        self.doc_ids: list[str] = []

    def fit(self, texts: list[str], doc_ids: list[str]) -> "BM25Index":
        self.doc_ids = list(doc_ids)
        self.vectorizer = CountVectorizer(
            analyzer=tokenize,
            max_features=self.max_features,
            min_df=self.min_df,
            dtype=np.float32,
        )
        X = self.vectorizer.fit_transform(texts).tocsr()
        n_docs, n_terms = X.shape
        df = np.bincount(X.indices, minlength=n_terms).astype(np.float32)
        idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
        avgdl = float(dl.mean()) if n_docs else 1.0

        rows = np.repeat(np.arange(n_docs, dtype=np.int32), np.diff(X.indptr))
        tf = X.data.astype(np.float32)
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl[rows] / max(avgdl, 1e-6))
        vals = idf[X.indices] * tf * (self.k1 + 1.0) / np.maximum(denom, 1e-9)
        self.matrix = sparse.csr_matrix(
            (vals.astype(np.float32), X.indices.copy(), X.indptr.copy()), shape=X.shape
        )
        log.info("BM25: %d 文档 × %d 词，nnz=%d", n_docs, n_terms, self.matrix.nnz)
        return self

    def score_all(self, text: str) -> np.ndarray | None:
        """全库 BM25 分数向量；查询没有有效词时返回 None。"""
        if self.vectorizer is None or self.matrix is None:
            return None
        q = self.vectorizer.transform([text])
        if q.nnz == 0:
            return None
        return np.asarray((self.matrix @ q.T).todense()).ravel()

    def topk(self, scores: np.ndarray | None, k: int) -> list[tuple[str, float]]:
        if scores is None:
            return []
        idx = _topk(scores, k)
        return [(self.doc_ids[i], float(scores[i])) for i in idx if scores[i] > 0]

    def search(self, text: str, k: int) -> list[tuple[str, float]]:
        return self.topk(self.score_all(text), k)

    def save(self, path: Path) -> None:
        joblib.dump(
            {"k1": self.k1, "b": self.b, "vectorizer": self.vectorizer,
             "matrix": self.matrix, "doc_ids": self.doc_ids},
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        obj = joblib.load(path)
        inst = cls(k1=obj["k1"], b=obj["b"])
        inst.vectorizer = obj["vectorizer"]
        inst.matrix = obj["matrix"]
        inst.doc_ids = obj["doc_ids"]
        return inst


class DenseIndex:
    def __init__(self, backend: str = "tfidf", dim: int = 256, model: str = "",
                 batch_size: int = 64, max_features: int = 200000, min_df: int = 3, seed: int = 42):
        self.backend = backend
        self.dim = dim
        self.model_name = model
        self.batch_size = batch_size
        self.max_features = max_features
        self.min_df = min_df
        self.seed = seed
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.model = None
        self.embeddings: np.ndarray | None = None
        self.sparse_matrix: sparse.csr_matrix | None = None
        self.doc_ids: list[str] = []

    def fit(self, texts: list[str], doc_ids: list[str]) -> "DenseIndex":
        self.doc_ids = list(doc_ids)
        if self.backend == "sbert":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "dense.backend=sbert 需要 sentence-transformers，"
                    "或把 index.dense.backend 改回 tfidf"
                ) from exc
            self.model = SentenceTransformer(self.model_name)
            emb = self.model.encode(
                texts, batch_size=self.batch_size, show_progress_bar=True,
                normalize_embeddings=True, convert_to_numpy=True,
            )
        elif self.backend == "sparse":
            # 纯稀疏 TF-IDF：不做 SVD 降维（不再混入 LSA 的低秩近似误差）
            self.vectorizer = TfidfVectorizer(
                analyzer=tokenize, max_features=self.max_features, min_df=self.min_df,
                dtype=np.float32, norm="l2",
            )
            self.sparse_matrix = self.vectorizer.fit_transform(texts).tocsr()
            log.info("Dense(sparse): %s, nnz=%d", self.sparse_matrix.shape, self.sparse_matrix.nnz)
            return self
        else:
            self.vectorizer = TfidfVectorizer(
                analyzer=tokenize, max_features=self.max_features, min_df=self.min_df, dtype=np.float32
            )
            X = self.vectorizer.fit_transform(texts)
            n_comp = max(2, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
            self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            emb = self.svd.fit_transform(X)
        self.embeddings = normalize(emb).astype(np.float32)
        log.info("Dense(%s): %s", self.backend, self.embeddings.shape)
        return self

    def encode_query(self, text: str) -> np.ndarray:
        if self.backend == "sbert":
            vec = self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
            return vec.astype(np.float32)
        if self.backend == "sparse":
            return self.vectorizer.transform([text]).tocsr()
        q = self.vectorizer.transform([text])
        vec = self.svd.transform(q)
        return normalize(vec)[0].astype(np.float32)

    def search(self, text: str, k: int) -> list[tuple[str, float]]:
        if self.backend == "sparse":
            if self.sparse_matrix is None:
                return []
            q = self.encode_query(text)
            scores = np.asarray((self.sparse_matrix @ q.T).todense()).ravel()
            idx = _topk(scores, k)
            return [(self.doc_ids[i], float(scores[i])) for i in idx]
        if self.embeddings is None:
            return []
        q = self.encode_query(text)
        scores = self.embeddings @ q
        idx = _topk(scores, k)
        return [(self.doc_ids[i], float(scores[i])) for i in idx]

    def save(self, index_dir: Path) -> None:
        if self.backend == "sparse":
            sparse.save_npz(index_dir / "dense_sparse.npz", self.sparse_matrix)
        else:
            np.save(index_dir / "dense_embeddings.npy", self.embeddings)
        joblib.dump(
            {"backend": self.backend, "dim": self.dim, "model_name": self.model_name,
             "vectorizer": self.vectorizer, "svd": self.svd, "doc_ids": self.doc_ids},
            index_dir / "dense_meta.pkl",
        )

    @classmethod
    def load(cls, index_dir: Path) -> "DenseIndex":
        meta = joblib.load(index_dir / "dense_meta.pkl")
        inst = cls(backend=meta["backend"], dim=meta["dim"], model=meta["model_name"])
        inst.vectorizer = meta["vectorizer"]
        inst.svd = meta["svd"]
        inst.doc_ids = meta["doc_ids"]
        if inst.backend == "sparse":
            inst.sparse_matrix = sparse.load_npz(index_dir / "dense_sparse.npz").tocsr()
        else:
            inst.embeddings = np.load(index_dir / "dense_embeddings.npy")
        if inst.backend == "sbert":
            from sentence_transformers import SentenceTransformer
            inst.model = SentenceTransformer(meta["model_name"])
        return inst


class ConceptIndex:
    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.matrix: sparse.csr_matrix | None = None
        self.doc_ids: list[str] = []
        self._tie_hash: np.ndarray | None = None

    def _ensure_tie_hash(self) -> np.ndarray:
        if self._tie_hash is None or len(self._tie_hash) != len(self.doc_ids):
            # 与 doc id 顺序无关的固定随机键：仅用于打破并列，不携带相关性信号
            self._tie_hash = np.random.RandomState(0).randint(
                0, 2**31 - 1, size=len(self.doc_ids)
            ).astype(np.int64)
        return self._tie_hash

    def fit(self, doc_ids: list[str], doc_concepts: list[list[tuple[str, float]]]) -> "ConceptIndex":
        self.doc_ids = list(doc_ids)
        rows, cols, vals = [], [], []
        for i, items in enumerate(doc_concepts):
            for concept, conf in items:
                j = self.vocab.setdefault(concept, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(conf)
        n_docs, n_concepts = len(doc_ids), max(1, len(self.vocab))
        M = sparse.csr_matrix(
            (
                np.asarray(vals, dtype=np.float32),
                (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
            ),
            shape=(n_docs, n_concepts),
        )
        df = np.bincount(M.indices, minlength=n_concepts).astype(np.float32)
        idf = np.log(1.0 + n_docs / (1.0 + df)).astype(np.float32)
        self.matrix = M.multiply(idf.reshape(1, -1)).tocsr()
        log.info("概念索引: %d 文档 × %d 概念，nnz=%d", n_docs, n_concepts, self.matrix.nnz)
        return self

    def search(self, weights: dict[str, float], k: int,
               tiebreak: np.ndarray | None = None) -> list[tuple[str, float]]:
        """tiebreak：与矩阵行对齐的次级分数（如 BM25），用于打破概念分数的并列。"""
        if self.matrix is None or not weights:
            return []
        concepts = [c for c in weights if c in self.vocab]
        if not concepts:
            return []
        idx = np.asarray([self.vocab[c] for c in concepts], dtype=np.int32)
        vals = np.asarray([weights[c] for c in concepts], dtype=np.float32)
        q = sparse.csr_matrix(
            (vals, (np.zeros(len(idx), dtype=np.int32), idx)),
            shape=(1, self.matrix.shape[1]),
        )
        scores = np.asarray((self.matrix @ q.T).todense()).ravel()
        tie_hash = self._ensure_tie_hash()
        kk = min(k, len(scores))
        part = np.argpartition(-scores, kk - 1)[:kk]
        thr = scores[part].min()
        cand = np.flatnonzero(scores >= thr)
        if tiebreak is not None and len(tiebreak) == len(scores):
            order = cand[np.lexsort((tie_hash[cand], -tiebreak[cand], -scores[cand]))][:kk]
        else:
            order = cand[np.lexsort((tie_hash[cand], -scores[cand]))][:kk]
        return [(self.doc_ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def save(self, path: Path) -> None:
        joblib.dump({"vocab": self.vocab, "matrix": self.matrix, "doc_ids": self.doc_ids}, path)

    @classmethod
    def load(cls, path: Path) -> "ConceptIndex":
        obj = joblib.load(path)
        inst = cls()
        inst.vocab = obj["vocab"]
        inst.matrix = obj["matrix"]
        inst.doc_ids = obj["doc_ids"]
        return inst


def build_all(cfg: Config) -> dict:
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    index_dir = processed / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    docs = pd.read_parquet(processed / "docs.parquet")
    doc_ids = docs["doc_id"].tolist()
    texts = docs["text"].tolist()
    log.info("建索引: %d 文档", len(texts))

    bm25 = BM25Index(
        k1=float(cfg.get("index.bm25.k1", 1.2)),
        b=float(cfg.get("index.bm25.b", 0.75)),
        max_features=int(cfg.get("index.bm25.max_features", 200000)),
        min_df=int(cfg.get("index.bm25.min_df", 3)),
    ).fit(texts, doc_ids)
    bm25.save(index_dir / "bm25.pkl")

    dense = DenseIndex(
        backend=cfg.get("index.dense.backend", "tfidf"),
        dim=int(cfg.get("index.dense.dim", 256)),
        model=cfg.get("index.dense.model", ""),
        batch_size=int(cfg.get("index.dense.batch_size", 64)),
        max_features=int(cfg.get("index.dense.max_features", 200000)),
        min_df=int(cfg.get("index.dense.min_df", 3)),
        seed=int(cfg.get("seed", 42)),
    ).fit(texts, doc_ids)
    dense.save(index_dir)

    per_doc: dict[str, list[tuple[str, float]]] = defaultdict(list)
    cpath = processed / "concepts.parquet"
    if cpath.exists():
        cdf = pd.read_parquet(cpath)
        for d, c, conf in zip(cdf["doc_id"].tolist(), cdf["concept"].tolist(), cdf["confidence"].tolist()):
            per_doc[d].append((c, float(conf)))
    concept = ConceptIndex().fit(doc_ids, [per_doc.get(d, []) for d in doc_ids])
    concept.save(index_dir / "concept.pkl")

    save_json(index_dir / "doc_ids.json", doc_ids)
    stats = {
        "n_docs": len(doc_ids),
        "n_terms": int(len(bm25.vectorizer.vocabulary_)),
        "dense_dim": int(dense.embeddings.shape[1]) if dense.embeddings is not None
        else int(dense.sparse_matrix.shape[1]),
        "n_concepts": len(concept.vocab),
        "backend": dense.backend,
    }
    save_json(index_dir / "index_stats.json", stats)
    return stats
