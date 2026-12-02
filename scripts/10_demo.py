"""步骤 10：单条查询演示。

用法：
    # 从 test 集挑一条，看各通道排名
    python scripts/10_demo.py --qid q0000123

    # 自动挑几条"BM25 很差、概念路很好"的查询
    python scripts/10_demo.py --auto 5

    # 现场输入一个问题
    python scripts/10_demo.py --query "how to compute the inverse of a 2x2 matrix" --tags "linear-algebra,matrices"

    # 顺便调大模型给出带引用的回答（需要 DEEPSEEK_API_KEY）
    python scripts/10_demo.py --qid q0000123 --answer
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.context import build_context, citation_support, load_texts  # noqa: E402
from mathrag.prompts import SYSTEM_PROMPT  # noqa: E402
from mathrag.retrieve import MSE_COMBOS, Retriever, _as_list  # noqa: E402
from mathrag.utils import get_logger, truncate  # noqa: E402

log = get_logger("10_demo")


def rank_of(run: list[tuple[str, float]], gold: list[str]) -> int | None:
    gold_set = set(gold)
    for i, (doc, _) in enumerate(run, start=1):
        if doc in gold_set:
            return i
    return None


def show_run(name: str, run, texts: dict, gold: list[str], top: int) -> None:
    if not gold:
        mark = ""
    else:
        rank = rank_of(run, gold)
        mark = f"  金标排名 {rank}" if rank else "  金标不在前 200"
    print(f"\n[{name}]{mark}")
    if not run:
        print("  （空）")
        return
    for i, (doc, score) in enumerate(run[:top], start=1):
        info = texts.get(doc, {})
        title = truncate(str(info.get("title", "")), 70)
        snippet = truncate(str(info.get("text", "")).replace("\n", " "), 120)
        flag = "  <= gold" if doc in set(gold) else ""
        print(f"  {i}. {doc}  score={score:.4f}{flag}")
        print(f"     {title}")
        print(f"     {snippet}")


def main() -> None:
    # 文档里有 ⊆、√ 这类符号，GBK 终端直接 print 会崩，统一降级成 "?"
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--qid", default=None, help="从 test 查询集里取一条")
    parser.add_argument("--query", default=None, help="现场输入的问题")
    parser.add_argument("--tags", default="", help="配合 --query 使用，逗号分隔")
    parser.add_argument("--auto", type=int, default=0, help="自动挑 N 条对比强烈的查询并列出")
    parser.add_argument("--scan", type=int, default=300, help="--auto 扫描的查询数")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--answer", action="store_true", help="调用大模型生成带引用的回答")
    parser.add_argument("--run", default="hybrid_all", help="生成回答时用哪组检索配置")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    dataset = cfg.get("dataset.name", "mse")
    processed = cfg.path("processed") / dataset
    queries = pd.read_parquet(processed / "queries_test.parquet")
    retriever = Retriever(cfg)

    # ---------------- 自动选例 ---------------- #
    if args.auto:
        rows = []
        for row in queries.head(args.scan).itertuples(index=False):
            runs = retriever.search_all(row.text, _as_list(row.tags))
            gold = _as_list(row.gold)
            fused = retriever.fuse(runs, MSE_COMBOS["hybrid_all"])
            rows.append({
                "qid": row.qid,
                "question": truncate(row.text.replace("\n", " "), 60),
                "bm25": rank_of(runs.get("bm25", []), gold) or 999,
                "concept": rank_of(runs.get("concept", []), gold) or 999,
                "hybrid": rank_of(fused, gold) or 999,
            })
        df = pd.DataFrame(rows)
        df["gap"] = df["bm25"] - df["concept"]
        best = df.sort_values(["gap", "hybrid"], ascending=[False, True]).head(args.auto)
        print(best.to_string(index=False))
        print("\n挑一条用 --qid 查看详情，例如：")
        print(f"  python scripts/10_demo.py --qid {best.iloc[0].qid}")
        return

    # ---------------- 选查询 ---------------- #
    if args.qid:
        matched = queries[queries["qid"] == args.qid]
        if matched.empty:
            raise SystemExit(f"找不到 {args.qid}，先用 --auto 看可选 qid")
        row = matched.iloc[0]
        query = {"qid": row["qid"], "text": row["text"], "tags": _as_list(row["tags"]), "gold": _as_list(row["gold"])}
    elif args.query:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        query = {"qid": "custom", "text": args.query, "tags": tags, "gold": []}
    else:
        row = queries.sample(n=1, random_state=int(cfg.get("seed", 42))).iloc[0]
        query = {"qid": row["qid"], "text": row["text"], "tags": _as_list(row["tags"]), "gold": _as_list(row["gold"])}

    text, tags, gold = query["text"], query["tags"], query["gold"]
    print("=" * 78)
    print(f"查询 {query['qid']}")
    print(truncate(text, 400))
    print(f"标签: {tags}")
    if gold:
        print(f"金标文档: {gold[0]}")

    # ---------------- 各通道 ---------------- #
    runs = retriever.search_all(text, tags)
    fused = retriever.fuse(runs, MSE_COMBOS["hybrid_all"])

    w0 = retriever.concept_weights(text, tags, expand=False)
    w1 = retriever.concept_weights(text, tags, expand=True)
    added = {k: v for k, v in w1.items() if k not in w0}
    print(f"\n[概念] 查询命中 {len(w0)} 个: {', '.join(sorted(w0))}")
    if added:
        shown = sorted(added.items(), key=lambda kv: -kv[1])[:8]
        print("[图扩展] 新增概念: " + ", ".join(f"{k}({v:.3f})" for k, v in shown))

    needed = set()
    for run in list(runs.values()) + [fused]:
        needed.update(doc for doc, _ in run[: args.top])
    texts = load_texts(processed / "docs.parquet", needed) if needed else {}

    show_run("BM25", runs.get("bm25", []), texts, gold, args.top)
    show_run("Dense(LSA)", runs.get("dense", []), texts, gold, args.top)
    show_run("Concept", runs.get("concept", []), texts, gold, args.top)
    show_run("Concept + graph", runs.get("concept_graph", []), texts, gold, args.top)
    show_run("Hybrid（最终）", fused, texts, gold, args.top)

    # ---------------- 可选：生成回答 ---------------- #
    if args.answer:
        sources = MSE_COMBOS.get(args.run, MSE_COMBOS["hybrid_all"])
        top_docs = [doc for doc, _ in retriever.fuse(runs, sources)][: int(cfg.get("rag.top_n", 5))]
        items = [(doc, texts.get(doc) or load_texts(processed / "docs.parquet", {doc}).get(doc, {}))
                 for doc in top_docs]
        items = [(d, t) for d, t in items if t]
        context, order = build_context(items, int(cfg.get("rag.max_context_chars", 6000)))
        prompt = f"【资料】\n{context}\n\n【问题】\n{text}"

        key_env = cfg.get("rag.api_key_env", "DEEPSEEK_API_KEY")
        api_key = os.environ.get(key_env) or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("\n[回答] 未设置 %s，下面是要发给模型的 prompt（可直接展示）:" % key_env)
            print(prompt[:1500])
            return
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=cfg.get("rag.base_url"))
        resp = client.chat.completions.create(
            model=cfg.get("rag.model", "deepseek-chat"),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=float(cfg.get("rag.temperature", 0.2)),
        )
        answer = resp.choices[0].message.content or ""
        print("\n[回答]")
        print(answer)
        checks = citation_support(answer, order, texts)
        if checks:
            print("\n[引用核对]")
            for item in checks:
                print(f"  [{item['citation']}] {item['doc_id']} overlap={item['overlap']:.2f} "
                      f"{'OK' if item['supported'] else '存疑'}")


if __name__ == "__main__":
    main()
