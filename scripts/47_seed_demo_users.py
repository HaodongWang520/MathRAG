"""步骤 47：生成 3 个演示用户及带时间戳的交互历史（写入 SQLite）。

用途：验证 user_id + 时间衰减 + 双画像；不碰真实数据，不写对话正文。
  u_calc      本科低年级，L2，近期集中在微积分/积分技巧（短期兴趣）
  u_analysis  研究生，L3，早期线性代数、近期实分析/测度论（兴趣漂移）
  u_cold      高中生，无任何交互（Bio 冷启动）

    python scripts/47_seed_demo_users.py --reset
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from mathrag.profile import SessionProfile  # noqa: E402
from mathrag.user_store import ProfileStore  # noqa: E402


def _now() -> datetime:
    return datetime.now().astimezone()


def _pick(queries: pd.DataFrame, tags: list[str], n: int, exclude: set[str]) -> pd.DataFrame:
    def norm(x):
        if isinstance(x, str):
            return [t.strip().lower() for t in x.replace("，", ",").split(",") if t.strip()]
        if x is None:
            return []
        return [str(t).lower() for t in x]

    mask = queries["tags"].map(lambda x: bool(set(norm(x)) & set(tags)))
    df = queries[mask & ~queries["qid"].isin(exclude)].head(n)
    if len(df) < n:
        df = queries[~queries["qid"].isin(exclude)].head(n)
    return df


def _event_tags(row_tags, focus: list[str]) -> list[str]:
    """事件只记与该用户兴趣相关的标签，避免一条多标签问题把主题带偏。"""
    all_tags = [str(t).lower() for t in row_tags]
    rel = [t for t in all_tags if t in set(focus)]
    return rel or all_tags


def _seed_calc(store: ProfileStore, queries: pd.DataFrame, now: datetime) -> None:
    user = "u_calc"
    focus = ["calculus", "integration", "derivatives"]
    store.upsert_user(user, "Undergraduate student studying calculus, linear algebra and integration techniques.")
    df = _pick(queries, focus, 14, set())
    days = [44, 40, 36, 33, 29, 25, 21, 18, 14, 11, 8, 5, 3, 1]
    for i, (_, row) in enumerate(df.iterrows()):
        ts = (now - timedelta(days=days[i], minutes=i * 7)).isoformat(timespec="seconds")
        tags = _event_tags(row["tags"], focus)
        store.log_event(user, row["qid"], "query", "ask", ts,
                        meta={"tags": tags, "qtype": str(row["qtype"])})
        gold = str(row["gold"][0]) if len(row["gold"]) else ""
        if gold:
            store.log_event(user, gold, "doc", "click", ts,
                            weight=1.0, meta={"tags": tags})
            if i % 4 == 0:
                store.log_event(user, gold, "doc", "save", ts,
                                weight=1.5, meta={"tags": tags})

    teach = SessionProfile(user)
    teach.stage, teach.goal = "本科低年级", "期末考试"
    teach.courses = ["微积分", "线性代数"]
    teach.level, teach.language = "L2", "中文"
    teach.styles = ["例子优先", "分步推导"]
    teach.mastered = ["求导法则", "矩阵乘法"]
    teach.weak = ["分部积分"]
    teach.note_error("符号错误", 2)
    teach.note_error("忽略定义域", 1)
    store.save_profile(user, {"teaching": teach.to_teaching_dict()})


def _seed_analysis(store: ProfileStore, queries: pd.DataFrame, now: datetime) -> None:
    user = "u_analysis"
    store.upsert_user(user, "Master's student in mathematics; research interests: real analysis, measure theory and functional analysis.")
    early = _pick(queries, ["linear-algebra", "vector-spaces", "matrices"], 8, set())
    late = _pick(queries, ["real-analysis", "measure-theory", "lebesgue-measure", "functional-analysis"], 14,
                 set(early["qid"]))
    all_rows = [(row, ["linear-algebra", "vector-spaces", "matrices"]) for _, row in early.iterrows()]
    all_rows += [(row, ["real-analysis", "measure-theory", "lebesgue-measure", "functional-analysis"])
                 for _, row in late.iterrows()]
    total = len(all_rows)
    for i, (row, focus) in enumerate(all_rows):
        days = 118 - int(i * (114 / max(1, total - 1)))
        ts = (now - timedelta(days=days, hours=i % 6)).isoformat(timespec="seconds")
        tags = _event_tags(row["tags"], focus)
        store.log_event(user, row["qid"], "query", "ask", ts,
                        meta={"tags": tags, "qtype": str(row["qtype"])})
        gold = str(row["gold"][0]) if len(row["gold"]) else ""
        if gold:
            store.log_event(user, gold, "doc", "click", ts, weight=1.2, meta={"tags": tags})

    teach = SessionProfile(user)
    teach.stage, teach.goal = "研究生", "科研/论文"
    teach.courses = ["实分析", "测度论", "泛函分析"]
    teach.level, teach.language = "L3", "中文"
    teach.styles = ["形式化陈述", "给反例与边界"]
    teach.mastered = ["测度论基础", "Lebesgue 积分"]
    teach.weak = ["一致可积性"]
    teach.note_error("条件检查遗漏", 3)
    store.save_profile(user, {"teaching": teach.to_teaching_dict()})


def _seed_cold(store: ProfileStore) -> None:
    user = "u_cold"
    store.upsert_user(user, "High school student learning basic functions and derivatives; wants intuitive explanations.")
    teach = SessionProfile(user)
    teach.stage, teach.goal = "高中", "兴趣拓展"
    teach.level, teach.language = "L1", "中文"
    teach.styles = ["先类比", "具体数字例子"]
    store.save_profile(user, {"teaching": teach.to_teaching_dict()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "profiles" / "profiles.sqlite"))
    ap.add_argument("--reset", action="store_true", help="先删除这三个演示用户")
    args = ap.parse_args()

    store = ProfileStore(args.db)
    if args.reset:
        for u in ("u_calc", "u_analysis", "u_cold"):
            store.delete_user(u)

    queries = pd.read_parquet(ROOT / "data" / "processed" / "mse" / "queries_test.parquet")
    now = _now()
    _seed_calc(store, queries, now)
    _seed_analysis(store, queries, now)
    _seed_cold(store)

    for u in store.list_users():
        n = len(store.events(u["user_id"]))
        print(f"{u['user_id']:<12} events={n:<4} bio={ (u['bio'] or '')[:60] }")
    print(f"\n已写入 {args.db}")


if __name__ == "__main__":
    main()
