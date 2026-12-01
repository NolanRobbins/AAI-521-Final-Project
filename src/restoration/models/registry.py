"""Download and locate checkpoints declared in ``configs/models.yaml``.

Two kinds of weights:

* **Pretrained** models (``models:``) go to the shared HF cache via ``snapshot_download``.
* **Fine-tuned** runs (``finetuned:``) come from our own Hub repo and are written as plain
  files into ``<checkpoint_root>/<run_name>/``, where the pipeline and ``evaluate.py``
  already look for them (decision D14).
"""

from __future__ import annotations

import logging
from pathlib import Path

from huggingface_hub import snapshot_download

from restoration.config import FinetunedSpec, ModelSpec, load_models_config

logger = logging.getLogger(__name__)

# Files kept for each fine-tuned run. ``last_state.pt`` (optimiser state, up to 2.7 GB)
# is only for resuming training, so it is never uploaded or downloaded.
RUN_FILES: tuple[str, ...] = ("best.safetensors", "config.json", "metrics.csv", "summary.json")
LORA_RUN_FILES: tuple[str, ...] = ("best_lora/*", "config.json", "metrics.csv", "summary.json")


def fetch_model(name: str, spec: ModelSpec, local_files_only: bool = False) -> Path:
    """Download (or locate in the HF cache) the files for one model.

    Args:
        name: Registry key (e.g. ``"colorize"``).
        spec: Model spec from the registry.
        local_files_only: If True, never hit the network (fails if not cached).

    Returns:
        Local snapshot directory containing the requested files.

    Raises:
        FileNotFoundError: If the snapshot contains none of the requested files.
    """
    path = Path(
        snapshot_download(
            repo_id=spec.repo_id,
            revision=spec.revision,
            allow_patterns=spec.allow_patterns,
            local_files_only=local_files_only,
        )
    )
    files = [p for p in path.rglob("*") if p.is_file()]
    if not files:
        raise FileNotFoundError(
            f"{name}: snapshot {path} has no files matching {spec.allow_patterns}"
        )
    size_mb = sum(p.stat().st_size for p in files) / 2**20
    logger.info("%-18s %-55s %4d files %8.1f MB", name, spec.repo_id, len(files), size_mb)
    return path


def model_path(name: str) -> Path:
    """Return the cached snapshot directory for a registry entry (no network access)."""
    spec = load_models_config().models[name]
    return fetch_model(name, spec, local_files_only=True)


def finetuned_patterns(task: str, run_name: str) -> list[str]:
    """Repo-relative file patterns for one fine-tuned run.

    Args:
        task: Task name (``"inpaint"`` stores a LoRA folder, the others one weights file).
        run_name: Run directory name, e.g. ``"denoise_scunet"``.

    Returns:
        Patterns such as ``"denoise_scunet/best.safetensors"``.
    """
    files = LORA_RUN_FILES if task == "inpaint" else RUN_FILES
    return [f"{run_name}/{name}" for name in files]


def fetch_finetuned(spec: FinetunedSpec, run_names: dict[str, str], dest: Path) -> Path:
    """Download our fine-tuned runs into ``dest`` (normally ``checkpoint_root()``).

    Files land as ``dest/<run_name>/...``, so the pipeline's existing lookup finds them
    without any path changes. Files already present and unchanged are skipped.

    Args:
        spec: The ``finetuned:`` entry from the model registry.
        run_names: Task -> run name (see :func:`restoration.config.train_run_names`).
        dest: Local checkpoint root.

    Returns:
        ``dest``.

    Raises:
        FileNotFoundError: If a run's weights are missing from the repo.
    """
    patterns = [p for task, run in run_names.items() for p in finetuned_patterns(task, run)]
    snapshot_download(
        repo_id=spec.repo_id,
        revision=spec.revision,
        allow_patterns=patterns,
        local_dir=dest,
    )
    for task, run in run_names.items():
        marker = dest / run / ("best_lora" if task == "inpaint" else "best.safetensors")
        if not marker.exists():
            raise FileNotFoundError(f"{task}: {spec.repo_id} has no {run}/ weights")
        logger.info("fine-tuned %-12s -> %s", task, dest / run)
    return dest
