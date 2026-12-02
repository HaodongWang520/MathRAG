"""步骤 5：建 BM25 / 向量 / 概念三套索引。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.index import build_all  # noqa: E402
from mathrag.utils import get_logger, set_seed  # noqa: E402

log = get_logger("05_index")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--dataset", choices=["mse", "proofwiki"], default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    if args.dataset:
        cfg.set("dataset.name", args.dataset)
    set_seed(int(cfg.get("seed", 42)))
    stats = build_all(cfg)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
