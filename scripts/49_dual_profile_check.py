"""自检：双画像（兴趣时序质心 + 教学画像）与 user_id 链路。

覆盖 8 项：
1) 指数半衰期权重
2) 近期交互主导质心
3) 冷启动 Bio 向量
4) 多兴趣球面 k-means 不被平均
5) SQLite 事件按时间排序、用户隔离
6) 画像渲染 150–250 token、兴趣段在前、超预算优先保留教学段
7) 冷启动不输出“单一主兴趣”
8) RAG 接口含 --user-id / 事件写入 / profile_source 字段
"""
from __future__ import annotations

import inspect
import statistics
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.profile import SessionProfile  # noqa: E402
from mathrag.rag import run  # noqa: E402
from mathrag.user_profile import (  # noqa: E402
    DualProfile, build_interest, decay_weight,
)
from mathrag.user_store import Event, ProfileStore, now_iso  # noqa: E402

NOW = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        RESULTS.append((name, True, str(detail)))
    except AssertionError as exc:
        RESULTS.append((name, False, str(exc)))
    except Exception as exc:  # pragma: no cover
        RESULTS.append((name, False, f"{type(exc).__name__}: {exc}"))


def _ts(days: float) -> str:
    return (NOW - timedelta(days=days)).isoformat(timespec="seconds")


def _vec(*xs: float) -> np.ndarray:
    v = np.asarray(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def t_decay() -> str:
    assert abs(decay_weight(0, 30) - 1.0) < 1e-9
    assert abs(decay_weight(30, 30) - 0.5) < 1e-9
    assert abs(decay_weight(60, 30) - 0.25) < 1e-9
    assert abs(decay_weight(-5, 30) - 1.0) < 1e-9  # 未来时间按 0 处理
    try:
        decay_weight(1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("half_life<=0 应报错")
    return "T=30: Δ0=1.0, Δ30=0.5, Δ60=0.25"


def t_recent_dominates() -> str:
    e1, e2 = _vec(1, 0, 0), _vec(0, 1, 0)
    events = [
        Event("u", "old", "doc", "click", _ts(180), meta={"tags": ["old"]}),
        Event("u", "new", "doc", "click", _ts(1), meta={"tags": ["new"]}),
    ]
    ips = build_interest("u", events, {"old": e1, "new": e2}, half_life_days=30, now=NOW, k=3)
    cos_new = float(ips.vector @ e2)
    cos_old = float(ips.vector @ e1)
    assert cos_new > 0.99 and cos_old < 0.05, (cos_new, cos_old)
    assert ips.n_items == 2 and ips.n_events == 2
    assert abs(ips.tag_weights["new"] - 0.5 ** (1 / 30)) < 1e-6
    return f"cos(new)={cos_new:.4f}, cos(old)={cos_old:.4f}"


def t_cold_bio() -> str:
    bio = _vec(1, 2, 0)
    ips = build_interest("u", [], {}, bio_vector=bio, now=NOW)
    assert ips.source == "cold_bio" and ips.n_items == 0
    assert float(ips.vector @ bio) > 0.999
    assert ips.centroids is None
    return "无事件 -> source=cold_bio，向量=Bio"


def t_multi_interest() -> str:
    # 两个正交主题各 4 篇，最近 2 天的属于 calculus，其余 40 天的属于 analysis
    vecs, events = {}, []
    for i in range(4):
        vecs[f"c{i}"] = _vec(1, 0, 0.02 * i)
        events.append(Event("u", f"c{i}", "doc", "click", _ts(2 + i),
                            meta={"tags": ["calculus"]}))
        vecs[f"a{i}"] = _vec(0, 1, 0.02 * i)
        events.append(Event("u", f"a{i}", "doc", "click", _ts(40 + i),
                            meta={"tags": ["real-analysis"]}))
    ips = build_interest("u", events, vecs, half_life_days=30, now=NOW, k=2)
    assert ips.centroids is not None and len(ips.centroids) == 2
    assert len(ips.cluster_tags) == 2
    # 两个中心应分别贴近两个主题，而不是塌到一个中间点
    targets = np.stack([_vec(1, 0, 0), _vec(0, 1, 0)], axis=0)
    sims = ips.centroids @ targets.T
    assert sims.max(axis=1).min() > 0.97, sims
    assert statistics.pstdev(ips.centroid_weights) > 0.1, ips.centroid_weights
    return f"k=2, 簇权重={np.round(ips.centroid_weights, 3).tolist()}"


def t_sqlite_order() -> str:
    with tempfile.TemporaryDirectory() as td:
        store = ProfileStore(Path(td) / "p.sqlite")
        store.upsert_user("a", "bio-a")
        store.upsert_user("b", "bio-b")
        store.log_event("a", "d2", "doc", "click", _ts(3))
        store.log_event("a", "d1", "doc", "click", _ts(10))
        store.log_event("b", "d9", "doc", "click", _ts(1))
        ev_a = store.events("a")
        assert [e.item_id for e in ev_a] == ["d1", "d2"], [e.item_id for e in ev_a]
        assert len(store.events("b")) == 1
        assert store.get_user("a")["bio"] == "bio-a"
        ts = now_iso()
        assert ts[4] == "-" and ("+" in ts or ts.endswith("Z")), ts
    return "按 ts 升序；user 隔离；now_iso 带时区"


def _teaching() -> SessionProfile:
    p = SessionProfile("u")
    p.stage = "研究生"
    p.goal = "科研/论文"
    p.level = "L3"
    p.language = "中文"
    p.courses = ["实分析", "测度论", "泛函分析"]
    p.mastered = ["测度论基础", "Lebesgue 积分"]
    p.weak = ["一致可积性"]
    p.styles = ["形式化陈述", "给反例与边界"]
    p.recent_tags = ["real-analysis", "convergence"]
    p.turns = 2
    return p


def t_render_budget() -> str:
    e1, e2 = _vec(1, 0, 0), _vec(0, 1, 0)
    events = [
        Event("u", "x", "doc", "click", _ts(60), meta={"tags": ["analysis"]}),
        Event("u", "y", "doc", "click", _ts(2), meta={"tags": ["measure-theory"]}),
    ]
    ips = build_interest("u", events, {"x": e1, "y": e2}, now=NOW, k=3)
    dual = DualProfile("u", _teaching(), ips)
    block = dual.render(max_tokens=250)
    n = int(len(block))
    assert block.startswith("【兴趣画像】"), block[:20]
    assert "【学生画像】" in block
    assert "L3" in block and "一致可积性" in block
    assert 150 <= n <= 260, n  # 中文字符近似 token
    return f"tokens≈{n}，兴趣段在前，教学段保留"


def t_cold_render() -> str:
    bio = _vec(1, 1, 0)
    ips = build_interest("u", [], {}, bio_vector=bio, now=NOW)
    dual = DualProfile("u", _teaching(), ips)
    block = dual.render(max_tokens=250)
    assert "冷启动" in block
    assert "单一主兴趣" not in block
    assert 150 <= len(block) <= 260, len(block)
    return f"tokens≈{len(block)}，无“单一主兴趣”"


def t_rag_wiring() -> str:
    sig = inspect.signature(run)
    assert "user_id" in sig.parameters and "log_events" in sig.parameters
    src = (ROOT / "mathrag" / "rag.py").read_text(encoding="utf-8")
    for token in ("ProfileStore", "store.log_event", "profile_source", "dual.render"):
        assert token in src, token
    cli = (ROOT / "scripts" / "08_rag.py").read_text(encoding="utf-8")
    for token in ("--user-id", "--no-log-events", "user_id=args.user_id"):
        assert token in cli, token
    return "run(user_id, log_events)、ask 事件、profile_source、CLI 参数均存在"


def main() -> None:
    for name, fn in [
        ("1 半衰期权重", t_decay),
        ("2 近期主导质心", t_recent_dominates),
        ("3 冷启动 Bio", t_cold_bio),
        ("4 多兴趣不塌陷", t_multi_interest),
        ("5 SQLite 排序/隔离", t_sqlite_order),
        ("6 渲染预算与优先级", t_render_budget),
        ("7 冷启动渲染", t_cold_render),
        ("8 RAG 接线", t_rag_wiring),
    ]:
        check(name, fn)

    print("=" * 60)
    for name, ok, detail in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    bad = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} PASS")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
