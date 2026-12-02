"""双画像：兴趣画像（时序语义质心）+ 教学画像（怎么讲）。

兴趣画像
--------
对每条历史交互按指数半衰期衰减：w_i = 2^(-Δt / T_half)，
对交互物品的语义向量做加权质心并归一化：
    μ = normalize( Σ w_i v_i / Σ w_i )
单质心之外再做球面 k-means，得到 k 个兴趣中心（避免两个主题被平均成中间点）；
冷启动时用 Bio 向量与历史做贝叶斯混合：μ = normalize((n0·μ_bio + Σw·μ_hist)/(n0+Σw))。

教学画像
--------
阶段、目标、解释深度 L1/L2/L3、已掌握/薄弱、错误模式、追问行为。
只从问卷与显式反馈更新，不从问题文本猜“薄弱点”，避免误判固化。

刻意不落盘到这个模块：持久化由 ``mathrag.user_store.ProfileStore`` 负责；
本模块只做计算、渲染，以及 ``build_dual/save_dual`` 的编排。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .minilm import MinilmIndex
from .profile import SessionProfile, estimate_tokens, render_profile
from .user_store import ProfileStore
from .vectors import DocVectors as _DocVectors

INTEREST_MAX_TOKENS = 80
TOTAL_MAX_TOKENS = 250


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v)) + 1e-12
    return (v / n).astype(np.float32)


def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(str(ts))


def decay_weight(delta_days: float, half_life_days: float) -> float:
    """指数半衰期权重；Δ 为负（未来时间）按 0 处理。"""
    if half_life_days <= 0:
        raise ValueError("half_life_days 必须为正")
    return float(0.5 ** (max(0.0, delta_days) / half_life_days))


def _spherical_kmeans(V: np.ndarray, w: np.ndarray, k: int, iters: int = 12,
                      seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """加权球面 k-means（余弦距离），返回中心 C(k,d) 与簇权重。"""
    n = len(V)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    # k-means++ 初始化（余弦距离）
    first = int(rng.choice(n, p=w / w.sum()))
    centers = [V[first]]
    for _ in range(1, k):
        sim = np.max(np.stack([V @ c for c in centers], axis=1), axis=1)
        dist = np.clip(1.0 - sim, 0, None)
        score = dist * w
        if score.sum() <= 1e-9:
            centers.append(V[int(rng.integers(n))])
        else:
            centers.append(V[int(rng.choice(n, p=score / score.sum()))])
    C = np.stack(centers).astype(np.float32)

    assign = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        assign = np.argmax(V @ C.T, axis=1)
        new = np.zeros_like(C)
        for j in range(k):
            mask = assign == j
            if mask.sum() == 0:
                sim = np.max(V @ C.T, axis=1)
                new[j] = V[int(np.argmin(sim))]
            else:
                new[j] = _normalize((V[mask] * w[mask, None]).sum(0))
        if np.allclose(new, C, atol=1e-5):
            C = new
            break
        C = new
    assign = np.argmax(V @ C.T, axis=1)
    cw = np.array([w[assign == j].sum() for j in range(k)], dtype=np.float64)
    cw = cw / max(1e-12, cw.sum())
    return C, cw


@dataclass
class InterestProfile:
    user_id: str
    vector: np.ndarray | None = None            # 单质心（已归一化）
    centroids: np.ndarray | None = None         # (k,d) 多兴趣中心
    centroid_weights: np.ndarray | None = None  # (k,)
    cluster_tags: list[list[str]] = field(default_factory=list)
    tag_weights: dict[str, float] = field(default_factory=dict)
    n_events: int = 0
    n_items: int = 0
    last_ts: str | None = None
    half_life_days: float = 30.0
    source: str = "none"                        # none | cold_bio | history | hybrid
    bio_vector: np.ndarray | None = None

    def is_empty(self) -> bool:
        return self.vector is None and self.centroids is None

    def top_tags(self, n: int = 4) -> list[str]:
        if not self.tag_weights:
            return []
        items = sorted(self.tag_weights.items(), key=lambda kv: -kv[1])
        return [k for k, _ in items[:n]]

    def similarity(self, qvec: np.ndarray, mode: str = "max") -> float:
        q = _normalize(np.asarray(qvec, dtype=np.float32))
        if self.centroids is not None and len(self.centroids):
            sims = self.centroids @ q
            if mode == "softmax" and self.centroid_weights is not None:
                logits = sims / 0.1
                p = np.exp(logits - logits.max())
                p = p / p.sum()
                return float((p * sims).sum())
            return float(np.max(sims))
        if self.vector is not None:
            return float(self.vector @ q)
        return 0.0

    def feature(self, qvec: np.ndarray) -> dict[str, float]:
        q = _normalize(np.asarray(qvec, dtype=np.float32))
        single = float(self.vector @ q) if self.vector is not None else 0.0
        if self.centroids is not None and len(self.centroids):
            sims = self.centroids @ q
            top1 = float(np.max(sims))
            p = np.exp(sims / 0.1)
            p = p / p.sum()
            entropy = float(-(p * np.log(p + 1e-12)).sum())
        else:
            top1, entropy = single, 0.0
        return {"profile_cos_single": single, "profile_cos_top1": top1,
                "profile_interest_entropy": entropy}


def build_interest(
    user_id: str,
    events: Iterable[Any],
    item_vectors: dict[str, np.ndarray],
    half_life_days: float | None = 30.0,
    now: datetime | None = None,
    k: int = 3,
    bio_vector: np.ndarray | None = None,
    bio_prior: float = 3.0,
    item_weight_cap: float | None = 2.0,
) -> InterestProfile:
    """从交互事件构建兴趣画像（只使用 item_kind=doc 且有向量的正反馈事件）。

    half_life_days=None 表示不衰减（uniform）；item_weight_cap=None 表示不限制单物品权重。
    """
    now = now or datetime.now().astimezone()
    events = list(events)
    per_item: dict[str, dict[str, Any]] = {}
    tag_weights: dict[str, float] = {}
    n_events = 0
    last_ts: str | None = None

    for ev in events:
        if getattr(ev, "item_kind", "") != "doc":
            continue
        if getattr(ev, "event_type", "") in ("skip", "downvote"):
            continue
        vid = str(ev.item_id)
        vec = item_vectors.get(vid)
        if vec is None:
            continue
        try:
            dt = (now - _parse_ts(ev.ts)).total_seconds() / 86400.0
        except Exception:
            continue
        base = 1.0 if half_life_days is None or half_life_days <= 0 else decay_weight(dt, half_life_days)
        w = base * float(getattr(ev, "weight", 1.0) or 1.0)
        if w <= 0:
            continue
        n_events += 1
        last_ts = max(last_ts, str(ev.ts)) if last_ts else str(ev.ts)
        rec = per_item.setdefault(vid, {"w": 0.0, "vec": vec, "tags": []})
        rec["w"] += w
        tags = list((getattr(ev, "meta", {}) or {}).get("tags") or [])
        rec["tags"].extend(tags)
        for t in tags:
            tag_weights[str(t).lower()] = tag_weights.get(str(t).lower(), 0.0) + w

    if not per_item:
        if bio_vector is not None:
            return InterestProfile(
                user_id=user_id, vector=_normalize(bio_vector), centroids=None,
                source="cold_bio", bio_vector=_normalize(bio_vector),
                half_life_days=float(half_life_days or 0.0),
            )
        return InterestProfile(user_id=user_id, half_life_days=float(half_life_days or 0.0))

    ids = list(per_item)
    # 单物品权重上限，防止一次连续点击主导质心
    if item_weight_cap is None:
        ws = np.array([per_item[i]["w"] for i in ids], dtype=np.float64)
    else:
        ws = np.array([min(per_item[i]["w"], float(item_weight_cap)) for i in ids], dtype=np.float64)
    V = np.stack([_normalize(per_item[i]["vec"]) for i in ids])
    hist = _normalize((V * ws[:, None]).sum(0))

    source = "history"
    if bio_vector is not None:
        b = _normalize(bio_vector)
        total = float(ws.sum())
        vector = _normalize((bio_prior * b + total * hist) / (bio_prior + total))
        source = "hybrid"
    else:
        vector = hist

    centroids, cw, cluster_tags = None, None, []
    if len(ids) >= max(2 * k, 4):
        try:
            C, cw = _spherical_kmeans(V, ws, k)
            assign = np.argmax(V @ C.T, axis=1)
            for j in range(len(C)):
                tag_sum: dict[str, float] = {}
                for idx in np.where(assign == j)[0]:
                    for t in per_item[ids[idx]]["tags"]:
                        key = str(t).lower()
                        tag_sum[key] = tag_sum.get(key, 0.0) + ws[idx]
                cluster_tags.append([k for k, _ in sorted(tag_sum.items(), key=lambda kv: -kv[1])[:3]])
            centroids = C
        except Exception:
            centroids, cw, cluster_tags = None, None, []

    return InterestProfile(
        user_id=user_id, vector=vector, centroids=centroids, centroid_weights=cw,
        cluster_tags=cluster_tags, tag_weights=tag_weights, n_events=n_events,
        n_items=len(ids), last_ts=last_ts,
        half_life_days=float(half_life_days or 0.0), source=source, bio_vector=bio_vector,
    )


@dataclass
class DualProfile:
    user_id: str
    teaching: SessionProfile
    interest: InterestProfile

    def render(self, max_tokens: int = TOTAL_MAX_TOKENS) -> str:
        """兴趣段（≤80 token）+ 教学段，合并后按总预算裁剪。"""
        blocks: list[str] = []
        if not self.interest.is_empty():
            blocks.append(self._render_interest())
        teach_budget = max(60, max_tokens - (INTEREST_MAX_TOKENS if blocks else 0))
        teach = render_profile(self.teaching, max_tokens=teach_budget)
        if teach:
            blocks.append(teach)
        if not blocks:
            return ""
        text = "\n".join(blocks)
        if estimate_tokens(text) > max_tokens:
            # 先砍兴趣段保留教学段：教学画像决定“怎么讲”，优先级更高
            if len(blocks) > 1:
                text = blocks[-1]
            while estimate_tokens(text) > max_tokens and len(text) > 40:
                text = text[:-1]
            text = text.rstrip() + "…"
        return text

    def _render_interest(self) -> str:
        ips = self.interest
        n = ips.n_items
        head = f"【兴趣画像】（时序加权质心，半衰期 {ips.half_life_days:g} 天；{n} 篇文献 / {ips.n_events} 次交互）"
        if ips.source == "cold_bio":
            head = "【兴趣画像】（冷启动：暂无交互，仅用 Bio 编码）"
        elif ips.source == "hybrid":
            head += "（Bio + 历史混合）"
        lines = [head]
        tags = ips.top_tags(4)
        if tags:
            lines.append("关注方向：" + "、".join(tags))
        if ips.centroids is not None and len(ips.centroids) > 1 and ips.centroid_weights is not None:
            parts = []
            for j, share in enumerate(ips.centroid_weights):
                label = "、".join(ips.cluster_tags[j]) if j < len(ips.cluster_tags) else f"簇{j+1}"
                parts.append(f"{label} {share*100:.0f}%")
            lines.append("兴趣结构：" + " / ".join(parts))
        elif ips.source != "cold_bio":
            lines.append("兴趣结构：单一主兴趣")
        text = "\n".join(lines)
        if estimate_tokens(text) > INTEREST_MAX_TOKENS:
            while estimate_tokens(text) > INTEREST_MAX_TOKENS and len(text) > 30:
                text = text[:-1]
            text = text.rstrip() + "…"
        return text

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "teaching": self.teaching.to_teaching_dict(),
            "interest": {
                "vector": self.interest.vector.tolist() if self.interest.vector is not None else None,
                "centroids": self.interest.centroids.tolist() if self.interest.centroids is not None else None,
                "centroid_weights": (self.interest.centroid_weights.tolist()
                                     if self.interest.centroid_weights is not None else None),
                "cluster_tags": self.interest.cluster_tags,
                "tag_weights": self.interest.tag_weights,
                "n_events": self.interest.n_events,
                "n_items": self.interest.n_items,
                "last_ts": self.interest.last_ts,
                "half_life_days": self.interest.half_life_days,
                "source": self.interest.source,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DualProfile":
        teaching = SessionProfile.from_teaching_dict(
            str(data.get("user_id", "")), data.get("teaching") or {}
        )
        raw = data.get("interest") or {}
        interest = InterestProfile(
            user_id=str(data.get("user_id", "")),
            vector=np.asarray(raw["vector"], dtype=np.float32) if raw.get("vector") else None,
            centroids=np.asarray(raw["centroids"], dtype=np.float32) if raw.get("centroids") else None,
            centroid_weights=np.asarray(raw["centroid_weights"], dtype=np.float32)
            if raw.get("centroid_weights") else None,
            cluster_tags=list(raw.get("cluster_tags") or []),
            tag_weights=dict(raw.get("tag_weights") or {}),
            n_events=int(raw.get("n_events") or 0),
            n_items=int(raw.get("n_items") or 0),
            last_ts=raw.get("last_ts"),
            half_life_days=float(raw.get("half_life_days") or 30.0),
            source=str(raw.get("source") or "none"),
        )
        return cls(user_id=str(data.get("user_id", "")), teaching=teaching, interest=interest)


def attention_similarity(
    query_vec: np.ndarray,
    centroids: np.ndarray,
    cluster_weights: np.ndarray,
    tau: float = 0.1,
) -> float:
    """查询对多兴趣中心的注意力加权相似度；比单质心更能区分“这次问的是哪一支”。"""
    if len(centroids) == 0:
        return 0.0
    q = _normalize(np.asarray(query_vec, dtype=np.float64))
    sims = centroids @ q
    logits = sims / max(tau, 1e-6)
    logits = logits - logits.max()
    p = np.exp(logits) * cluster_weights
    p = p / max(p.sum(), 1e-12)
    return float((p * sims).sum())


def build_dual(
    store: ProfileStore,
    user_id: str,
    index_dir: str | Path,
    half_life_days: float = 30.0,
    k: int = 3,
    encoder: MinilmIndex | None = None,
    bio_prior: float = 3.0,
) -> DualProfile:
    """读取事件 → 兴趣质心；教学画像沿用已存快照或新建。"""
    index_dir = Path(index_dir)
    existing = store.load_profile(user_id)
    teaching = (
        SessionProfile.from_teaching_dict(user_id, (existing or {}).get("teaching") or {})
        if existing else SessionProfile(user_id)
    )

    events = store.events(user_id)
    docs = _DocVectors(
        index_dir / "dense_minilm.npy",
        index_dir / "dense_minilm_ids.json",
        normalize=False,
    )
    item_vectors = docs.many([e.item_id for e in events if e.item_kind == "doc"])

    bio_vector = None
    user = store.get_user(user_id) or {}
    bio = (user.get("bio") or "").strip()
    if bio and encoder is not None:
        bio_vector = encoder.encode([bio])[0]

    interest = build_interest(
        user_id=user_id, events=events, item_vectors=item_vectors,
        half_life_days=half_life_days, k=k, bio_vector=bio_vector, bio_prior=bio_prior,
    )
    return DualProfile(user_id=user_id, teaching=teaching, interest=interest)


def save_dual(store: ProfileStore, profile: DualProfile) -> dict[str, Any]:
    payload = profile.to_dict()
    # 记录构建时刻的事件水位，供 63 做增量判断；即使同一秒内新增事件也不会漏。
    payload.setdefault("meta", {})["event_watermark"] = store.max_event_id(profile.user_id)
    store.save_profile(profile.user_id, payload)
    return payload
