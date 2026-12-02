"""步骤 3：建概念词表、抽概念、导出人工校验样本。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.concepts import export_annotation, run  # noqa: E402
from mathrag.config import Config  # noqa: E402
from mathrag.utils import get_logger, set_seed  # noqa: E402

log = get_logger("03_concepts")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--export-annotation", type=int, default=0,
                        help="导出 N 条待人工标注的样本（0 表示不导出）")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    set_seed(int(cfg.get("seed", 42)))
    stats = run(cfg)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.export_annotation > 0:
        export_annotation(cfg, args.export_annotation)


if __name__ == "__main__":
    main()
