"""步骤 1：下载数据（已下载过会跳过）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mathrag.config import Config  # noqa: E402
from mathrag.data import download_all  # noqa: E402
from mathrag.utils import get_logger, set_seed  # noqa: E402

log = get_logger("01_download")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--only", choices=["mse", "proofwiki"], default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = Config.load(args.config, ROOT)
    set_seed(int(cfg.get("seed", 42)))
    download_all(cfg, force=args.force, only=args.only)
    log.info("数据就绪")


if __name__ == "__main__":
    main()
