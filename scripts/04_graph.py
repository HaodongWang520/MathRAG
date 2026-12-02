"""步骤 4：概念共现图 + 社区发现。仅对 mse 有效。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.graph import build  # noqa: E402
from mathrag.utils import get_logger, set_seed  # noqa: E402

log = get_logger("04_graph")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    if cfg.get("dataset.name") != "mse":
        raise SystemExit("概念图只对 mse 有意义（proofwiki 没有标签）")
    set_seed(int(cfg.get("seed", 42)))
    stats = build(cfg)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
