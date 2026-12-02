"""Upload our fine-tuned checkpoints to the team's Hugging Face repo (decision D14).

Pushes ``<checkpoint_root>/<run_name>/`` for every task (weights, config, metrics,
summary; never ``last_state.pt``) plus a generated model card, as a single commit.
Re-running after retraining one model replaces just that run's files, so a better
inpainting LoRA can be swapped in without touching the others.

Requires a write token: run ``hf auth login`` once.

Usage:
    python scripts/upload_checkpoints.py --dry-run          # list what would be pushed
    python scripts/upload_checkpoints.py                    # all four runs
    python scripts/upload_checkpoints.py --tasks inpaint -m "LoRA v2 (rank 16)"
    python scripts/upload_checkpoints.py --card-only        # README.md only, weights untouched
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from restoration.config import checkpoint_root, load_models_config, logs_dir, train_run_names
from restoration.models.registry import finetuned_patterns
from restoration.utils.logging import setup_logging

logger = logging.getLogger("upload_checkpoints")


def collect_files(root: Path, run_names: dict[str, str]) -> list[Path]:
    """Local files to upload, relative to ``root``.

    Raises:
        FileNotFoundError: If a selected run has no weights locally.
    """
    files: list[Path] = []
    for task, run in run_names.items():
        found = sorted(
            p.relative_to(root)
            for pattern in finetuned_patterns(task, run)
            for p in root.glob(pattern)
            if p.is_file()
        )
        if not any(p.suffix == ".safetensors" for p in found):
            raise FileNotFoundError(f"{task}: no weights under {root / run}")
        files.extend(found)
    return files


def model_card(root: Path, run_names: dict[str, str]) -> str:
    """Markdown model card summarising each run from its ``summary.json``.

    Each task's base model is the registry entry of the same name (``configs/models.yaml``).
    """
    registry = load_models_config().models
    rows = []
    for task, run in run_names.items():
        summary_path = root / run / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        metric = next(((k, v) for k, v in summary.items() if k.startswith("best_")), None)
        score = f"{metric[0][5:].upper()} {metric[1]:.4g}" if metric else "n/a"
        base = registry[task].repo_id
        rows.append(
            f"| {task} | `{run}/` | [{base}](https://huggingface.co/{base}) "
            f"| {summary.get('steps', 'n/a')} | {score} |"
        )
    table = "\n".join(rows)
    # No base_model in the front matter: the Hub reads a list as a merge (decisions D14).
    return f"""---
license: other
tags:
  - image-restoration
  - old-photo-restoration
---

# AAI-521 Group 3: fine-tuned restoration checkpoints

Fine-tuned weights for the four-stage historical-photo restoration pipeline in
[NolanRobbins/AAI-521-Final-Project](https://github.com/NolanRobbins/AAI-521-Final-Project)
(University of San Diego, AAI-521 Applied Computer Vision). Each model was fine-tuned on
synthetically degraded Library of Congress FSA/OWI color (1939-1944) and DOCUMERICA
(1972-1977) photographs.

| Task | Folder | Base model | Steps | Best validation score |
|---|---|---|---|---|
{table}

This repo bundles four separately fine-tuned models, so no single `base_model` is declared
in the metadata; each task's base model is linked in the table above.

`scripts/download_models.py` places these folders under `$AAI521_DATA_ROOT/checkpoints/`,
where the pipeline loads them automatically. Each folder holds the best checkpoint
(`best.safetensors`, or `best_lora/` for the SD 1.5 inpainting LoRA), the training config,
and the per-step validation metrics.

**License.** Each set of weights is a derivative of its base model and is distributed
under that model's license; see the linked model cards.
"""


def main(argv: list[str] | None = None) -> int:
    """Upload the selected runs; returns a process exit code."""
    spec = load_models_config().finetuned
    all_runs = train_run_names()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=spec.repo_id if spec else None)
    parser.add_argument("--tasks", nargs="+", choices=sorted(all_runs), default=list(all_runs))
    parser.add_argument("-m", "--message", help="commit message")
    parser.add_argument("--private", action="store_true", help="create the repo as private")
    parser.add_argument("--dry-run", action="store_true", help="list files, push nothing")
    parser.add_argument(
        "--card-only", action="store_true", help="regenerate and upload only README.md"
    )
    args = parser.parse_args(argv)
    setup_logging(logs_dir(), "upload_checkpoints")

    if not args.repo_id or args.repo_id.startswith("HF_ORG/"):
        parser.error("set finetuned.repo_id in configs/models.yaml (or pass --repo-id)")

    root = checkpoint_root()
    if args.card_only:
        # The card always describes all four runs. Weights are untouched, so the pinned
        # finetuned.revision stays valid (download_models.py never fetches README.md).
        readme = model_card(root, all_runs)
        if args.dry_run:
            print(readme)
            return 0
        info = HfApi().upload_file(
            path_or_fileobj=readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=args.message or "Update model card",
        )
        logger.info("Pushed %s", info.commit_url)
        return 0

    run_names = {t: all_runs[t] for t in args.tasks}
    files = collect_files(root, run_names)
    total_mb = sum((root / f).stat().st_size for f in files) / 2**20
    for f in files:
        logger.info("%8.1f MB  %s", (root / f).stat().st_size / 2**20, f.as_posix())
    logger.info("%d files, %.1f MB -> %s", len(files), total_mb, args.repo_id)
    if args.dry_run:
        return 0

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    # The card always describes all four runs, even when only one is being replaced.
    card = model_card(root, all_runs).encode("utf-8")
    ops = [
        CommitOperationAdd(path_in_repo=f.as_posix(), path_or_fileobj=str(root / f)) for f in files
    ]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card))
    commit = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=ops,
        commit_message=args.message or "Upload fine-tuned checkpoints",
    )
    logger.info("Pushed %s", commit.commit_url)
    logger.info(
        "To pin this version, set finetuned.revision: %s in configs/models.yaml", commit.oid
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
