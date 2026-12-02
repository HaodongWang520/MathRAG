"""步骤 6：跑检索对照实验（可选先在 dev 上调融合权重）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.retrieve import run_experiments, tune_weights  # noqa: E402
from mathrag.utils import get_logger, set_seed  # noqa: E402

log = get_logger("06_retrieve")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--dataset", choices=["mse", "proofwiki"], default=None)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--tune", action="store_true", help="在 dev 上网格搜索融合权重")
    parser.add_argument(
        "--use-question",
        action="store_true",
        help="使用 question+answer 融合 BM25 索引（bm25_question.pkl），用于两模式消融",
    )
    parser.add_argument(
        "--bm25-file",
        default=None,
        help="直接指定 index 目录下的 BM25 文件名，如 bm25_question.pkl",
    )
    parser.add_argument("--out-dir", default=None, help="覆盖结果输出目录（默认 results）")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    if args.dataset:
        cfg.set("dataset.name", args.dataset)
    if args.use_question:
        cfg.set("retrieve.bm25_file", "bm25_question.pkl")
    if args.bm25_file:
        cfg.set("retrieve.bm25_file", args.bm25_file)
    if args.out_dir:
        cfg.set("paths.results", args.out_dir)
    set_seed(int(cfg.get("seed", 42)))

    if args.tune:
        tune_weights(cfg)
    run_experiments(cfg, split=args.split)
    log.info("结果已写入 %s", cfg.path("results"))


if __name__ == "__main__":
    main()
