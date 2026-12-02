"""步骤 3b：读取人工标注结果，计算概念抽取的 P/R/F1。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.concepts import score_annotation  # noqa: E402
from mathrag.config import Config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--annotations", default=None,
                        help="标注后的 CSV，默认 data/processed/mse/annotation_sample.csv")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    path = args.annotations or str(cfg.path("processed") / "mse" / "annotation_sample.csv")
    stats = score_annotation(path)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
