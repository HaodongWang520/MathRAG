"""步骤 7：把 results/ 汇总成可直接粘进报告的表格。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.report import (  # noqa: E402
    load_runs, markdown_table, paired_comparison, qtype_table,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", default=None, help="可选：同时写入 Markdown 文件")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    dataset = args.dataset or cfg.get("dataset.name", "mse")
    runs = load_runs(cfg.path("results"), dataset, args.split)
    if not runs:
        raise SystemExit(f"没有找到 {dataset} / {args.split} 的结果，先运行 06_retrieve.py")

    blocks = [f"## {dataset} / {args.split}", "", markdown_table(runs), ""]
    qt = qtype_table(runs, ["bm25", "concept", "hybrid_all", "hybrid_rerank"])
    if qt:
        blocks += ["### 按查询类型分层（nDCG@10）", "", qt, ""]
    for other in ("hybrid_bd", "hybrid_all", "concept"):
        line = paired_comparison(runs, "hybrid_rerank", other)
        if line:
            blocks += [f"- {line}"]
    for other in ("hybrid_bd", "hybrid_all", "concept"):
        line = paired_comparison(runs, "hybrid_all_graph", other)
        if line:
            blocks += [f"- {line}"]
    text = "\n".join(blocks)
    print(text)

    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
