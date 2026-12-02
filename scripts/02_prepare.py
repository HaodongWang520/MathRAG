"""步骤 2：解析原始数据，生成 docs / queries 与统计。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.data import prepare  # noqa: E402
from mathrag.utils import get_logger, set_seed  # noqa: E402

log = get_logger("02_prepare")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--dataset", choices=["mse", "proofwiki"], default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    if args.dataset:
        cfg.set("dataset.name", args.dataset)
    set_seed(int(cfg.get("seed", 42)))
    prepare(cfg)


if __name__ == "__main__":
    main()
