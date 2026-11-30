"""Unit tests for classical baselines and the evaluation harness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from restoration.data import degradations as deg
from restoration.evaluation import baselines, harness


@pytest.fixture
def smooth() -> deg.FloatImage:
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    return np.stack([xx / 63, yy / 63, 0.5 * np.ones_like(xx)], axis=-1).astype(np.float32)


def test_nlm_reduces_noise(smooth: deg.FloatImage) -> None:
    noisy = deg.add_gaussian_noise(smooth, 0.08, np.random.default_rng(0))
    out = baselines.nlm_denoise(noisy)
    assert np.abs(out - smooth).mean() < np.abs(noisy - smooth).mean()


def test_bicubic_scales(smooth: deg.FloatImage) -> None:
    assert baselines.bicubic_upscale(smooth[:16, :20]).shape == (64, 80, 3)


def test_telea_only_changes_hole(smooth: deg.FloatImage) -> None:
    mask = np.zeros(smooth.shape[:2], dtype=bool)
    mask[30:34, 10:50] = True
    damaged = smooth.copy()
    damaged[mask] = 1.0
    out = baselines.telea_inpaint(damaged, mask)
    assert np.abs(out[mask] - smooth[mask]).mean() < 0.05
    np.testing.assert_allclose(out[~mask], smooth[~mask], atol=1 / 255 + 1e-6)


def _items(n: int = 6) -> list[harness.TestItem]:
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        target = rng.random((32, 32, 3), dtype=np.float32)
        out.append(harness.TestItem(i, deg.add_gaussian_noise(target, 0.1, rng), target))
    return out


def test_evaluate_task_scores_every_method_on_every_image() -> None:
    items = _items()
    targets = {it.index: it.target for it in items}
    methods: dict[str, harness.Method] = {
        "identity": lambda s: s["inp"],
        "oracle": lambda s: targets[s["index"]],
    }
    frame = harness.evaluate_task("denoise", items, methods, torch.device("cpu"))
    assert len(frame) == 12 and set(frame["method"]) == {"identity", "oracle"}
    summary = harness.summarise(frame)
    assert list(summary.index) == ["identity", "oracle"]
    assert summary.loc["oracle", ("psnr", "mean")] > 90
    assert summary.loc["oracle", ("lpips", "mean")] < summary.loc["identity", ("lpips", "mean")]


def test_paired_bootstrap_ci_contains_true_difference() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(30, 2, 200)
    frame = pd.DataFrame(
        {
            "method": ["a"] * 200 + ["b"] * 200,
            "image": list(range(200)) * 2,
            "psnr": np.concatenate([base + 1.0 + rng.normal(0, 0.2, 200), base]),
        }
    )
    mean, lo, hi = harness.paired_bootstrap(frame, "psnr", "a", "b")
    assert lo < 1.0 < hi and mean == pytest.approx(1.0, abs=0.1)
    assert hi - lo < 0.2  # pairing removes the large between-image variance


def test_slugify_is_filesystem_safe() -> None:
    assert harness.slugify("SD 1.5 inpaint + LoRA (fine-tuned)") == "sd_1_5_inpaint_lora_fine_tuned"


def test_examples_round_trip(tmp_path: Path) -> None:
    items = _items(4)
    mask = np.zeros((32, 32), dtype=bool)
    mask[:4] = True
    items[0] = harness.TestItem(0, items[0].inp, items[0].target, mask, "procedural")
    harness.evaluate_task(
        "denoise",
        items,
        {"Identity (zero-shot)": lambda s: s["inp"]},
        torch.device("cpu"),
        examples_dir=tmp_path,
        n_examples=2,
    )
    loaded = harness.load_examples(tmp_path, "denoise")
    assert set(loaded) == {"_input", "_target", "_mask", "identity_zero_shot"}
    assert sorted(loaded["identity_zero_shot"]) == [0, 1]  # only the first n_examples
    assert list(loaded["_mask"]) == [0]
    np.testing.assert_allclose(loaded["identity_zero_shot"][1], items[1].inp, atol=0.5 / 255 + 1e-6)


def test_method_family_from_label() -> None:
    assert harness.method_family("SCUNet (fine-tuned)") == "fine_tuned"
    assert harness.method_family("pipeline (zero-shot)") == "zero_shot"
    assert harness.method_family("OpenCV Telea") == "baseline"


def _paired_frame() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    base = rng.normal(30, 2, 100)
    return pd.DataFrame(
        {
            "method": ["X (fine-tuned)"] * 100 + ["X (zero-shot)"] * 100,
            "image": list(range(100)) * 2,
            "psnr": np.concatenate([base + 0.5, base]),
            "lpips": np.concatenate([np.full(100, 0.3), np.full(100, 0.2)]),
        }
    )


def test_mean_ci_table_brackets_the_mean() -> None:
    table = harness.mean_ci_table(_paired_frame(), ["psnr", "lpips"])
    assert len(table) == 4 and list(table["method"].unique()) == ["X (fine-tuned)", "X (zero-shot)"]
    assert (table["lo"] <= table["mean"]).all() and (table["mean"] <= table["hi"]).all()


def test_paired_table_respects_metric_direction() -> None:
    table = harness.paired_table(
        _paired_frame(), [("X (fine-tuned)", "X (zero-shot)")], ["psnr", "lpips"]
    ).set_index("metric")
    assert table.loc["psnr", "improves"] == True  # noqa: E712  # +0.5 dB everywhere
    assert table.loc["lpips", "improves"] == False  # noqa: E712  # +0.1 LPIPS is worse
    assert table.loc["psnr", "diff"] == pytest.approx(0.5)


def test_plot_method_intervals_draws_one_panel_per_metric() -> None:
    from restoration.evaluation.plotting import plot_method_intervals

    fig = plot_method_intervals(
        harness.mean_ci_table(_paired_frame(), ["psnr", "lpips"]), ["psnr", "lpips"]
    )
    assert len(fig.axes) == 2
