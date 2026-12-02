from __future__ import annotations

import itertools
import pickle
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .config import Config
from .utils import get_logger, save_json

log = get_logger("graph")


def build(cfg: Config) -> dict:
    processed = cfg.path("processed") / cfg.get("dataset.name", "mse")
    concepts = pd.read_parquet(processed / "concepts.parquet")

    min_cooccur = int(cfg.get("graph.min_cooccur", 5))
    top_k = int(cfg.get("graph.top_k", 20))
    smooth = float(cfg.get("graph.pmi_smooth", 1.0))
    max_per_doc = int(cfg.get("graph.max_concepts_per_doc", 10))
    seed = int(cfg.get("seed", 42))

    # 先按文档聚合，每篇只保留置信度最高的若干个概念，避免长文档把图连成团
    by_doc: dict[str, list[str]] = {}
    for doc_id, concept, conf in zip(
        concepts["doc_id"].tolist(), concepts["concept"].tolist(), concepts["confidence"].tolist()
    ):
        by_doc.setdefault(doc_id, []).append((concept, conf))

    concept_count: Counter = Counter()
    pair_count: Counter = Counter()
    for items in by_doc.values():
        items.sort(key=lambda x: -x[1])
        uniq = []
        for concept, _ in items:
            if concept not in uniq:
                uniq.append(concept)
        uniq = uniq[:max_per_doc]
        for c in uniq:
            concept_count[c] += 1
        for a, b in itertools.combinations(sorted(uniq), 2):
            pair_count[(a, b)] += 1

    n_docs = max(1, len(by_doc))
    log.info("文档 %d，概念 %d，概念对 %d", n_docs, len(concept_count), len(pair_count))

    # PMI 加权：抑制"函数""微积分"这类到处出现的概念
    edges: list[tuple[str, str, float]] = []
    for (a, b), co in pair_count.items():
        if co < min_cooccur:
            continue
        pmi = np.log((co + smooth) * n_docs / ((concept_count[a] + smooth) * (concept_count[b] + smooth)))
        if pmi <= 0:
            continue
        edges.append((a, b, float(pmi)))

    graph = nx.Graph()
    for concept, count in concept_count.items():
        graph.add_node(concept, count=count)
    for a, b, w in edges:
        graph.add_edge(a, b, weight=w)

    # 每个节点只保留最强的 top_k 个邻居
    pruned = nx.Graph()
    pruned.add_nodes_from(graph.nodes(data=True))
    for node in graph.nodes:
        nbrs = sorted(graph[node].items(), key=lambda kv: -kv[1]["weight"])[:top_k]
        for nb, attrs in nbrs:
            if not pruned.has_edge(node, nb):
                pruned.add_edge(node, nb, weight=attrs["weight"])

    neighbors = {
        node: [[nb, round(float(attrs["weight"]), 6)] for nb, attrs in
               sorted(pruned[node].items(), key=lambda kv: -kv[1]["weight"])]
        for node in pruned.nodes
    }

    communities = nx.community.louvain_communities(pruned, weight="weight", seed=seed) if pruned.number_of_edges() else []
    modularity = (
        float(nx.community.modularity(pruned, communities, weight="weight")) if communities else 0.0
    )
    community_of: dict[str, int] = {}
    community_rows = []
    for idx, members in enumerate(sorted(communities, key=len, reverse=True)):
        ranked = sorted(members, key=lambda c: -concept_count.get(c, 0))
        for concept in members:
            community_of[concept] = idx
        community_rows.append({"community": idx, "size": len(members), "top_members": ", ".join(ranked[:10])})

    # 社区标签写进图，供检索阶段做"同社区扩展"限制
    for concept, cid in community_of.items():
        if concept in pruned:
            pruned.nodes[concept]["community"] = cid

    with open(processed / "graph.pkl", "wb") as f:
        pickle.dump(pruned, f)
    save_json(processed / "neighbors.json", neighbors)
    save_json(processed / "communities.json", community_of)
    pd.DataFrame(community_rows).to_csv(processed / "communities.tsv", sep="\t", index=False)

    degrees = [d for _, d in pruned.degree()]
    stats = {
        "n_nodes": int(pruned.number_of_nodes()),
        "n_edges": int(pruned.number_of_edges()),
        "avg_degree": float(np.mean(degrees)) if degrees else 0.0,
        "density": float(nx.density(pruned)) if pruned.number_of_nodes() > 1 else 0.0,
        "n_communities": len(communities),
        "modularity": modularity,
        "n_docs_with_concepts": n_docs,
    }
    save_json(processed / "graph_stats.json", stats)
    log.info(
        "图: %d 节点 / %d 边 / 平均度 %.1f / 模块度 %.3f / %d 个社区",
        stats["n_nodes"], stats["n_edges"], stats["avg_degree"], modularity, len(communities),
    )
    return stats
