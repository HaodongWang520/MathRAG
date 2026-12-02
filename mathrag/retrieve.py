from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .config import Config
from .concepts import ConceptExtractor
from .evaluate import aggregate, by_group, metrics_for_query
from .index import BM25Index, ConceptIndex, DenseIndex
from .utils import get_logger, load_json, save_json

log = get_logger("retrieve")

# 报告里固定报这四个，避免 ks 一改表格就膨胀
REPORT_METRICS = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]

MSE_COMBOS = {
    "bm25": ["bm25"],
    "dense": ["dense"],
    "concept": ["concept"],
    "concept_graph": ["concept_graph"],
    "hybrid_bd": ["bm25", "dense"],
    "hybrid_all": ["bm25", "dense", "concept"],
    "hybrid_all_graph": ["bm25", "dense", "concept_graph"],
}
PW_COMBOS = {
    "bm25": ["bm25"],
    "dense": ["dense"],
    "hybrid_bd": ["bm25", "dense"],
}


class Retriever:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dataset = cfg.get("dataset.name", "mse")
        self.processed = cfg.path("processed") / self.dataset
        index_dir = self.processed / "index"

        bm25_file = str(cfg.get("retrieve.bm25_file", "bm25.pkl"))
        bm25_path = index_dir / bm25_file
        if not bm25_path.exists():
            raise FileNotFoundError(
                f"缺少 BM25 索引 {bm25_path}（retrieve.bm25_file={bm25_file}）；"
                "question 模式请先运行 scripts/21_build_question.py"
            )
        self.bm25 = BM25Index.load(bm25_path)
        log.info("BM25 索引: %s", bm25_file)
        if str(cfg.get("index.dense.backend", "tfidf")) == "minilm":
            from .minilm import MinilmIndex

            self.dense = MinilmIndex.load(
                index_dir,
                cfg.get("index.dense.minilm_dir"),
                int(cfg.get("index.dense.max_length", 256)),
            )
        else:
            self.dense = DenseIndex.load(index_dir)
        self.concept = ConceptIndex.load(index_dir / "concept.pkl")

        vocab_path = self.processed / "vocab.json"
        vocab = load_json(vocab_path) if vocab_path.exists() else {"concepts": [], "variants": {}}
        self.extractor = ConceptExtractor(vocab)

        neighbors_path = self.processed / "neighbors.json"
        self.neighbors = load_json(neighbors_path) if neighbors_path.exists() else {}
        communities_path = self.processed / "communities.json"
        self.community = load_json(communities_path) if communities_path.exists() else {}

        self.depth = int(cfg.get("retrieve.depth", 200))
        self.ks = [int(k) for k in cfg.get("retrieve.ks", [10, 100])]
        self.fusion = cfg.get("retrieve.fusion", "weighted")
        self.rrf_k = int(cfg.get("retrieve.rrf_k", 60))
        self.weights = dict(cfg.get("retrieve.weights", {}))
        self.text_conf = float(cfg.get("concepts.text_confidence", 0.6))
        self.hops = int(cfg.get("retrieve.graph_expand.hops", 1))
        # budget = 邻居概念的总权重占原查询概念总权重的比例，避免扩展把原查询淹没
        self.expand_budget = float(
            cfg.get("retrieve.graph_expand.budget", cfg.get("retrieve.graph_expand.decay", 0.2))
        )
        self.top_neighbors = int(cfg.get("retrieve.graph_expand.top_neighbors", 5))
        self.same_community = bool(cfg.get("retrieve.graph_expand.same_community", True))

        tuned_name = str(cfg.get("retrieve.tuned_weights_file", "tuned_weights.json"))
        if tuned_name:
            tuned = cfg.path("results") / tuned_name
            if tuned.exists():
                self.weights.update(load_json(tuned))
                log.info("加载调好的融合权重: %s", self.weights)

    # ------------------------------------------------------------------ #
    def concept_weights(self, text: str, tags: list[str], expand: bool = False) -> dict[str, float]:
        weights: dict[str, float] = {}
        for concept in self.extractor.from_tags(tags):
            weights[concept] = max(weights.get(concept, 0.0), 1.0)
        for concept in self.extractor.from_text(text):
            weights.setdefault(concept, self.text_conf)
        return self._expand(weights) if expand else weights

    def _expand(self, weights: dict[str, float]) -> dict[str, float]:
        """按"总预算"扩展：邻居概念合计只占原查询的一小部分权重。"""
        if self.expand_budget <= 0 or not self.neighbors:
            return dict(weights)

        out = dict(weights)
        base_mass = sum(weights.values()) or 1.0
        frontier = dict(weights)

        for _ in range(max(1, self.hops)):
            candidates: dict[str, float] = {}
            for concept, weight in frontier.items():
                nbrs = self.neighbors.get(concept, [])
                if self.same_community and self.community:
                    cid = self.community.get(concept)
                    nbrs = [(nb, ew) for nb, ew in nbrs if self.community.get(nb) == cid]
                nbrs = nbrs[: self.top_neighbors]
                if not nbrs:
                    continue
                max_w = max(ew for _, ew in nbrs) or 1.0
                for nb, edge_w in nbrs:
                    if nb in weights:  # 原查询里的概念不再加权重
                        continue
                    value = weight * (edge_w / max_w)
                    if value > candidates.get(nb, 0.0):
                        candidates[nb] = value
            if not candidates:
                break

            total = sum(candidates.values())
            scale = self.expand_budget * base_mass / total if total > 0 else 0.0
            frontier = {}
            for nb, value in candidates.items():
                value *= scale
                if value > out.get(nb, 0.0):
                    out[nb] = value
                    frontier[nb] = value
            if not frontier:
                break
        return out

    def search_components(self, text: str, tags: list[str],
                          with_graph: bool = False) -> dict[str, list[tuple[str, float]]]:
        """三路召回；concept 用 BM25 分数做并列 tie-break（概念分是集合和，并列极多）。"""
        bm25_scores = self.bm25.score_all(text)
        runs: dict[str, list[tuple[str, float]]] = {
            "bm25": self.bm25.topk(bm25_scores, self.depth),
            "dense": self.dense.search(text, self.depth),
        }
        if self.extractor.concepts:
            runs["concept"] = self.concept.search(
                self.concept_weights(text, tags, expand=False), self.depth, tiebreak=bm25_scores
            )
            if with_graph:
                runs["concept_graph"] = self.concept.search(
                    self.concept_weights(text, tags, expand=True), self.depth, tiebreak=bm25_scores
                )
        return runs

    def search_all(self, text: str, tags: list[str]) -> dict[str, list[tuple[str, float]]]:
        return self.search_components(text, tags, with_graph=True)

    # ------------------------------------------------------------------ #
    def fuse(self, runs: dict[str, list[tuple[str, float]]], sources: list[str],
             weights: dict[str, float] | None = None) -> list[tuple[str, float]]:
        active = weights if weights is not None else self.weights
        if self.fusion == "rrf":
            scores: dict[str, float] = defaultdict(float)
            for name in sources:
                for rank, (doc, _) in enumerate(runs.get(name, [])):
                    scores[doc] += 1.0 / (self.rrf_k + rank + 1)
        else:
            scores = defaultdict(float)
            for name in sources:
                run = runs.get(name, [])
                if not run:
                    continue
                weight = active.get("concept" if name.startswith("concept") else name, 1.0)
                hi = max(s for _, s in run)
                lo = min(s for _, s in run)
                span = hi - lo
                for doc, score in run:
                    norm = (score - lo) / span if span > 1e-9 else 1.0
                    scores[doc] += weight * norm
        return sorted(scores.items(), key=lambda kv: -kv[1])


# ---------------------------------------------------------------------- #
# 实验
# ---------------------------------------------------------------------- #
def _load_queries(cfg: Config, split: str) -> pd.DataFrame:
    path = cfg.path("processed") / cfg.get("dataset.name", "mse") / f"queries_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}，请先运行 02_prepare.py")
    return pd.read_parquet(path)


def _as_list(value) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return []


def _run_once(retriever: Retriever, queries: pd.DataFrame, combos: dict[str, list[str]],
              depth: int) -> dict[str, dict]:
    """对每个查询只算一次各路召回，再按 combo 融合，避免重复计算。"""
    cached = []
    for _, row in queries.iterrows():
        runs = retriever.search_all(row["text"], _as_list(row["tags"]))
        cached.append({"row": row, "runs": runs})

    results: dict[str, list[dict]] = {name: [] for name in combos}
    for item in cached:
        row, runs = item["row"], item["runs"]
        gold = _as_list(row["gold"])
        grades_list = _as_list(row["gold_grades"])
        if len(grades_list) != len(gold):
            grades_list = [1.0] * len(gold)
        grades = {d: float(g) for d, g in zip(gold, grades_list)}
        for name, sources in combos.items():
            # hybrid_bd 固定 1:1，作为"不调权的朴素融合"基线；调权后的效果看 hybrid_all
            override = {"bm25": 1.0, "dense": 1.0} if name == "hybrid_bd" else None
            ranked = [doc for doc, _ in retriever.fuse(runs, sources, override)][:depth]
            m = metrics_for_query(ranked, gold, grades, retriever.ks)
            m["qid"] = str(row["qid"])
            m["qtype"] = str(row.get("qtype", "unknown"))
            m["top10"] = ranked[:10]
            m["hit"] = any(d in grades for d in ranked[:10])
            results[name].append(m)
    return results


def run_experiments(cfg: Config, split: str = "test") -> dict[str, dict]:
    dataset = cfg.get("dataset.name", "mse")
    combos = MSE_COMBOS if dataset == "mse" else PW_COMBOS
    queries = _load_queries(cfg, split)
    queries = queries.copy()
    if "gold_grades" not in queries.columns:
        queries["gold_grades"] = queries["gold"].apply(lambda g: [1.0] * len(g))
    if "tags" not in queries.columns:
        queries["tags"] = pd.Series([[] for _ in range(len(queries))], index=queries.index)
    if "qtype" not in queries.columns:
        queries["qtype"] = "unknown"
    log.info("split=%s，查询 %d 条", split, len(queries))

    retriever = Retriever(cfg)
    per_run = _run_once(retriever, queries, combos, retriever.depth)

    out_dir = cfg.path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    available = set(per_run[next(iter(per_run))][0].keys()) if per_run else set()
    metric_names = [m for m in REPORT_METRICS if m in available]
    summary = {}
    for name, rows in per_run.items():
        agg = aggregate(rows, metric_names)
        summary[name] = {
            "dataset": dataset,
            "split": split,
            "run": name,
            "n_queries": len(rows),
            "fusion": retriever.fusion,
            "weights": retriever.weights,
            "metrics": agg,
            "by_qtype": by_group(rows, "qtype", metric_names),
            "per_query": rows,
        }
        save_json(out_dir / f"{dataset}_{name}_{split}.json", summary[name])
        log.info(
            "%-18s nDCG@10=%.4f  Recall@100=%.4f",
            name,
            agg.get("ndcg@10", {}).get("mean", 0.0),
            agg.get("recall@100", {}).get("mean", 0.0),
        )
    return summary


def tune_weights(cfg: Config) -> dict:
    """在 dev 上网格搜索加权融合的权重，以 nDCG@10 为准。"""
    dataset = cfg.get("dataset.name", "mse")
    if dataset != "mse":
        log.warning("proofwiki 没有概念索引，跳过调权重")
        return {}
    queries = _load_queries(cfg, "dev")
    retriever = Retriever(cfg)
    cached = []
    for _, row in queries.iterrows():
        cached.append((row, retriever.search_all(row["text"], _as_list(row["tags"]))))
    log.info("dev 查询 %d 条，开始网格搜索", len(cached))

    grid = {
        "bm25": [0.0, 0.5, 1.0, 2.0],
        "dense": [0.0, 0.2, 0.5, 1.0],
        "concept": [0.1, 0.3, 0.6, 1.0],
    }
    best = (-1.0, dict(retriever.weights))
    for bm25_w, dense_w, concept_w in itertools.product(grid["bm25"], grid["dense"], grid["concept"]):
        retriever.weights = {"bm25": bm25_w, "dense": dense_w, "concept": concept_w}
        values = []
        for row, runs in cached:
            ranked = [d for d, _ in retriever.fuse(runs, MSE_COMBOS["hybrid_all"])][:10]
            gold = _as_list(row["gold"])
            grades_list = _as_list(row["gold_grades"])
            if len(grades_list) != len(gold):
                grades_list = [1.0] * len(gold)
            grades = {d: float(g) for d, g in zip(gold, grades_list)}
            values.append(metrics_for_query(ranked, gold, grades, [10]).get("ndcg@10", 0.0))
        score = float(sum(values) / max(1, len(values)))
        if score > best[0]:
            best = (score, dict(retriever.weights))

    tuned = best[1]
    save_json(cfg.path("results") / "tuned_weights.json", tuned)
    log.info("最佳权重 %s（dev nDCG@10=%.4f）", tuned, best[0])
    return tuned
