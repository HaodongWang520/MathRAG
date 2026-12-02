from __future__ import annotations

import hashlib
from collections import Counter

import joblib
import numpy as np
import pandas as pd

from .config import Config
from .retrieve import Retriever, _as_list
from .utils import get_logger, tokenize

log = get_logger("rerank")

FEATURES = [
    "bm25_rank_inv",
    "dense_rank_inv",
    "concept_rank_inv",
    "fused_rank_inv",
    "bm25_score_norm",
    "dense_score_norm",
    "concept_score_norm",
    "fused_score_norm",
    "n_sources",
    "tag_overlap",
    "tag_jaccard",
    "all_tags",
    "tag_idf_sum",
    "fml_overlap",
    "fml_jaccard",
    "concept_overlap",
    "concept_idf_sum",
    "concept_jaccard",
    "concept_max_conf",
    "doc_len_log",
    "query_len_log",
    "ppr_sum",
    "ppr_max",
    "ppr_cos",
]
TAG_FEATURES = ["tag_overlap", "tag_jaccard", "all_tags", "tag_idf_sum"]
RANK_FEATURES = [
    "bm25_rank_inv",
    "dense_rank_inv",
    "concept_rank_inv",
    "fused_rank_inv",
    "bm25_score_norm",
    "dense_score_norm",
    "concept_score_norm",
    "fused_score_norm",
    "n_sources",
]


def _normalize(run: list[tuple[str, float]]) -> dict[str, float]:
    """对单路召回分数做 min-max 归一化，用于候选池截断与特征。"""
    if not run:
        return {}
    hi = max(s for _, s in run)
    lo = min(s for _, s in run)
    span = hi - lo
    return {doc: (s - lo) / span if span > 1e-9 else 1.0 for doc, s in run}


def _tie_key(doc: str) -> str:
    """与 doc id 顺序无关的稳定并列键，避免按 id 排序把“查询-金标同号”变成泄漏。"""
    return hashlib.md5(doc.encode("utf-8")).hexdigest()[:12]


class FeatureBuilder:
    """三路召回（bm25/dense/concept）取并集成候选池，再抽查询-文档特征。

    池子按“各路上最大归一化分数”截断到 pool 大小，由重排模型负责最终排序；
    与加权融合不同，任何一路召回到的文档都有机会进入池子。
    """

    def __init__(self, cfg: Config, retriever: Retriever, depth: int = 4000, pool: int = 1500):
        self.retriever = retriever
        self.depth = depth
        self.pool = pool
        self.pool_mode = str(cfg.get("rerank.pool_mode", "rrf"))
        self.pool_rrf_k = int(cfg.get("rerank.pool_rrf_k", 60))
        pool_weights = cfg.get("rerank.pool_rrf_weights", {"bm25": 0.5, "dense": 0.0, "concept": 1.0})
        self.pool_rrf_weights = {str(k): float(v) for k, v in dict(pool_weights).items()}

        # 可选钩子（默认 None，行为与原先完全一致，供候选池消融实验用）：
        #   pool_extra_run(text, tags) -> [(doc, score)]：额外一路，只参与候选池组成，
        #       不计入 n_sources、不进特征，用于“四路并池”这类实验；
        #   pool_extra_weight：上面那一路在池内 RRF 的权重；
        #   pool_filter(doc) -> bool：候选过滤，在池截断之前生效（社区门控等）。
        self.pool_extra_run = None
        self.pool_extra_weight = 0.3
        self.pool_filter = None
        # 是否把概念图扩展路（concept_graph）也召回进来；只在候选池组成里用，
        # 不计入 n_sources，避免改变特征口径。
        self.with_graph = False
        processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
        docs = pd.read_parquet(processed / "docs.parquet", columns=["doc_id", "tags", "n_chars"])
        self.doc_tags: dict[str, set[str]] = {}
        self.doc_len: dict[str, int] = {}
        for doc_id, tags, n_chars in zip(docs["doc_id"].tolist(), docs["tags"].tolist(), docs["n_chars"].tolist()):
            self.doc_tags[doc_id] = set(tags.tolist() if hasattr(tags, "tolist") else tags)
            self.doc_len[doc_id] = int(n_chars)
        tag_df = Counter()
        for tags in self.doc_tags.values():
            tag_df.update(tags)
        total = max(1, len(self.doc_tags))
        self.tag_idf = {t: float(np.log((total + 1) / (c + 1))) for t, c in tag_df.items()}

        # 概念匹配强度：concept 召回分数是集合和，并列时靠这些特征区分
        cpath = processed / "concepts.parquet"
        self.doc_concepts: dict[str, dict[str, float]] = {}
        self.concept_idf: dict[str, float] = {}
        if cpath.exists():
            cdf = pd.read_parquet(cpath, columns=["doc_id", "concept", "confidence"])
            concept_df: Counter = Counter()
            for doc_id, concept, conf in zip(
                cdf["doc_id"].tolist(), cdf["concept"].tolist(), cdf["confidence"].tolist()
            ):
                self.doc_concepts.setdefault(doc_id, {})[concept] = float(conf)
                concept_df[concept] += 1
            self.concept_idf = {
                c: float(np.log((total + 1) / (v + 1))) for c, v in concept_df.items()
            }
            log.info("概念特征: %d 文档, %d 概念", len(self.doc_concepts), len(self.concept_idf))

        # 概念图上的 PPR：查询概念做种子，文档概念分布取稳态概率质量
        from .ppr import ConceptPPR

        self.ppr = ConceptPPR.load(processed / "neighbors.json")

        # 每个文档的公式 token 集合：第一次计算后落盘缓存，之后直接加载
        fml_cache = processed / "fml_tokens.pkl"
        if fml_cache.exists():
            self.doc_fml = joblib.load(fml_cache)
        else:
            texts = pd.read_parquet(processed / "docs.parquet", columns=["doc_id", "text"])
            self.doc_fml = {
                doc_id: {t for t in tokenize(text) if t.startswith("fml")}
                for doc_id, text in zip(texts["doc_id"].tolist(), texts["text"].tolist())
            }
            joblib.dump(self.doc_fml, fml_cache)
            log.info("已计算并缓存 %d 个文档的公式 token 集合 -> %s", len(self.doc_fml), fml_cache.name)

    def build(self, row) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        text = row.text if hasattr(row, "text") else row["text"]
        tags = _as_list(row.tags if hasattr(row, "tags") else row["tags"])
        gold = _as_list(row.gold if hasattr(row, "gold") else row["gold"])

        runs = self.retriever.search_components(text, tags, with_graph=self.with_graph)
        missing = self.depth + 1
        rank: dict[str, dict[str, int]] = {}
        norm: dict[str, dict[str, float]] = {}
        for name, run in runs.items():
            rank[name] = {doc: i + 1 for i, (doc, _) in enumerate(run)}
            norm[name] = _normalize(run)

        fused = self.retriever.fuse(runs, ["bm25", "dense", "concept"])
        rank["fused"] = {doc: i + 1 for i, (doc, _) in enumerate(fused)}
        norm["fused"] = _normalize(fused)

        if self.pool_mode == "rrf":
            rrf_score: dict[str, float] = {}
            for name, run in runs.items():
                weight = self.pool_rrf_weights.get(name, 1.0)
                if not weight:
                    continue
                for i, (doc, _) in enumerate(run):
                    rrf_score[doc] = rrf_score.get(doc, 0.0) + weight / (self.pool_rrf_k + i + 1)
            if self.pool_extra_run is not None:
                w_extra = float(self.pool_extra_weight)
                for i, (doc, _s) in enumerate(self.pool_extra_run(text, tags) or []):
                    rrf_score[doc] = rrf_score.get(doc, 0.0) + w_extra / (self.pool_rrf_k + i + 1)
            order = sorted(rrf_score.items(), key=lambda kv: (-kv[1], _tie_key(kv[0])))
            if self.pool_filter is not None:
                order = [kv for kv in order if self.pool_filter(kv[0])]
            pool = [doc for doc, _ in order[: self.pool]]
        else:
            pool_score: dict[str, float] = {}
            for name in runs:
                for doc, s in norm[name].items():
                    if s > pool_score.get(doc, -1.0):
                        pool_score[doc] = s
            pool = [doc for doc, _ in sorted(pool_score.items(), key=lambda kv: (-kv[1], _tie_key(kv[0])))[: self.pool]]
        if not pool:
            return np.zeros((0, len(FEATURES)), dtype=np.float32), np.zeros(0, dtype=np.int8), [], gold

        q_tags = set(tags)
        q_fml = {t for t in tokenize(text) if t.startswith("fml")}
        q_concepts = set(self.retriever.concept_weights(text, tags))
        ppr_vec = None
        ppr_norm = 0.0
        if self.ppr is not None:
            ppr_vec = self.ppr.scores(self.retriever.concept_weights(text, tags, expand=False))
            ppr_norm = float(np.linalg.norm(ppr_vec))
        q_len = len(text)
        rows, labels = [], []
        for doc in pool:
            d_tags = self.doc_tags.get(doc, set())
            inter = q_tags & d_tags
            union = q_tags | d_tags
            d_fml = self.doc_fml.get(doc, set())
            inter_fml = q_fml & d_fml
            dc = self.doc_concepts.get(doc, {})
            inter_c = q_concepts & dc.keys()
            if ppr_vec is not None and dc:
                ppr_sum = 0.0
                ppr_max = 0.0
                sq = 0.0
                for c, conf in dc.items():
                    i = self.ppr.index.get(c)
                    if i is None:
                        continue
                    v = float(ppr_vec[i]) * conf
                    ppr_sum += v
                    if v > ppr_max:
                        ppr_max = v
                    sq += conf * conf
                ppr_cos = ppr_sum / (float(np.sqrt(sq)) * ppr_norm) if sq > 0 and ppr_norm > 0 else 0.0
            else:
                ppr_sum = ppr_max = ppr_cos = 0.0
            rows.append([
                1.0 / rank["bm25"].get(doc, missing),
                1.0 / rank["dense"].get(doc, missing),
                1.0 / rank["concept"].get(doc, missing),
                1.0 / rank["fused"].get(doc, missing),
                norm["bm25"].get(doc, 0.0),
                norm["dense"].get(doc, 0.0),
                norm["concept"].get(doc, 0.0),
                norm["fused"].get(doc, 0.0),
                float(sum(1 for name in ("bm25", "dense", "concept") if doc in rank[name])),
                len(inter),
                len(inter) / max(1, len(union)),
                float(bool(inter) and len(inter) == len(q_tags)),
                sum(self.tag_idf.get(t, 0.0) for t in inter),
                len(inter_fml),
                len(inter_fml) / max(1, len(q_fml | d_fml)),
                len(inter_c),
                sum(self.concept_idf.get(c, 0.0) for c in inter_c),
                len(inter_c) / max(1, len(q_concepts | dc.keys())),
                max((dc[c] for c in inter_c), default=0.0),
                float(np.log1p(self.doc_len.get(doc, 0))),
                float(np.log1p(q_len)),
                ppr_sum,
                ppr_max,
                ppr_cos,
            ])
            labels.append(1 if doc in set(gold) else 0)
        return (
            np.asarray(rows, dtype=np.float32),
            np.asarray(labels, dtype=np.int8),
            pool,
            gold,
        )


def build_dataset(cfg: Config, retriever: Retriever, split: str, n: int | None = None,
                  depth: int = 2000, pool: int = 500) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    queries = pd.read_parquet(processed / f"queries_{split}.parquet")
    if n and len(queries) > n:
        queries = queries.sample(n=n, random_state=int(cfg.get("seed", 42)))
    builder = FeatureBuilder(cfg, retriever, depth=depth, pool=pool)

    X_parts, y_parts, meta = [], [], []
    for row in queries.itertuples(index=False):
        X, y, ids, gold = builder.build(row)
        if len(ids) == 0:
            continue
        X_parts.append(X)
        y_parts.append(y)
        meta.append({"qid": row.qid, "qtype": getattr(row, "qtype", "unknown"), "ids": ids, "gold": gold})
    X = np.vstack(X_parts) if X_parts else np.zeros((0, len(FEATURES)), dtype=np.float32)
    y = np.concatenate(y_parts) if y_parts else np.zeros(0, dtype=np.int8)
    log.info("%s: %d 条查询, %d 个候选, %d 个正例", split, len(meta), len(y), int(y.sum()))
    return X, y, meta
