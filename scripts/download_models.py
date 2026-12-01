"""Download the checkpoints listed in ``configs/models.yaml``.

Pretrained models go to the HF cache. Our fine-tuned runs (``finetuned:``, decision D14)
are written into ``$AAI521_DATA_ROOT/checkpoints/<run_name>/``, where the pipeline,
web app and ``evaluate.py`` pick them up automatically.

Usage:
    python scripts/download_models.py                    # all models + fine-tuned runs
    python scripts/download_models.py --models colorize super_resolution
    python scripts/download_models.py --no-finetuned     # pretrained only
    python scripts/download_models.py --models --finetuned   # fine-tuned runs only
"""

from __future__ import annotations

import argparse
import logging
import sys

from restoration.config import checkpoint_root, load_models_config, logs_dir, train_run_names
from restoration.models.registry import fetch_finetuned, fetch_model
from restoration.utils.logging import setup_logging

logger = logging.getLogger("download_models")


def main(argv: list[str] | None = None) -> int:
    """Download requested models; returns a process exit code."""
    config = load_models_config()
    registry = config.models
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", choices=sorted(registry), default=list(registry))
    parser.add_argument(
        "--finetuned",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also fetch our fine-tuned runs into the checkpoint root (default: on)",
    )
    args = parser.parse_args(argv)
    setup_logging(logs_dir(), "download_models")

    failed: list[str] = []
    for name in args.models:
        try:
            fetch_model(name, registry[name])
        except Exception:  # keep going so one gated/missing repo doesn't block the rest
            logger.exception("Model %s failed", name)
            failed.append(name)
    if args.finetuned:
        if config.finetuned is None or config.finetuned.repo_id.startswith("HF_ORG/"):
            logger.warning("No finetuned.repo_id in configs/models.yaml; using pretrained only")
        else:
            try:
                fetch_finetuned(config.finetuned, train_run_names(), checkpoint_root())
            except Exception:
                logger.exception("Fine-tuned checkpoints failed")
                failed.append("finetuned")
    if failed:
        logger.error("Failed models: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
