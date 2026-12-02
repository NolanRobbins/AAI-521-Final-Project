"""Fine-tuned checkpoint layout shared by upload_checkpoints.py and download_models.py."""

from __future__ import annotations

from pathlib import Path

from restoration.config import load_models_config, train_run_names
from restoration.models.registry import finetuned_patterns


def test_train_run_names_cover_all_tasks() -> None:
    names = train_run_names()
    assert set(names) == {"denoise", "inpaint", "colorize", "super_resolution"}
    assert all(names.values())


def test_finetuned_patterns_skip_optimizer_state() -> None:
    for task, run in train_run_names().items():
        patterns = finetuned_patterns(task, run)
        assert all(p.startswith(f"{run}/") for p in patterns)
        assert not any("last_state" in p for p in patterns)


def test_inpaint_uploads_lora_folder_others_one_file() -> None:
    assert "inp/best_lora/*" in finetuned_patterns("inpaint", "inp")
    assert "dn/best.safetensors" in finetuned_patterns("denoise", "dn")
    assert not any("best_lora" in p for p in finetuned_patterns("denoise", "dn"))


def test_models_yaml_has_finetuned_entry_and_task_bases() -> None:
    config = load_models_config()
    assert config.finetuned is not None
    # The model card names each task's base model by the same registry key.
    assert set(train_run_names()) <= set(config.models)


def test_patterns_match_checkpoint_layout(tmp_path: Path) -> None:
    run = tmp_path / "denoise_scunet"
    run.mkdir()
    for name in ("best.safetensors", "config.json", "metrics.csv", "last_state.pt"):
        (run / name).write_bytes(b"x")
    matched = {
        p.name for pat in finetuned_patterns("denoise", run.name) for p in tmp_path.glob(pat)
    }
    assert matched == {"best.safetensors", "config.json", "metrics.csv"}
