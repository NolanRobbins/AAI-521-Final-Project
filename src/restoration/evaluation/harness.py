"""Held-out test-set evaluation: baselines vs zero-shot vs fine-tuned, per image.

For every task we build a *fixed* set of test pairs (the test split, degradations seeded
by image index, identical for every method) and score every method on every image.
Per-image rows make paired statistics possible: the fine-tuned vs zero-shot difference
is reported with a paired bootstrap 95 % confidence interval, which is far tighter (and
more honest) than comparing two independent means.

Inpainting rows also carry the mask type (procedural / NVIDIA) and the hole fraction, so
results can be stratified, since classical diffusion-style fill and generative fill behave
very differently on thin scratches vs large holes.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from restoration.data import degradations as deg
from restoration.evaluation import baselines, metrics
from restoration.training.datasets import PairDatasetConfig, RestorationPairs, Task

logger = logging.getLogger(__name__)

FloatImage = deg.FloatImage
Method = Callable[[dict[str, Any]], FloatImage]
LOWER_IS_BETTER = {"lpips", "ciede2000"}


@dataclass(frozen=True)
class TestItem:
    """One test pair as numpy arrays plus metadata."""

    index: int
    inp: FloatImage
    target: FloatImage
    mask: np.ndarray | None = None
    mask_type: str = ""


def _hwc(t: torch.Tensor) -> FloatImage:
    return np.ascontiguousarray(t.permute(1, 2, 0).numpy(), dtype=np.float32)


def build_test_items(
    task: Task, limit: int, patch_size: int, seed: int = 521, **kwargs: Any
) -> list[TestItem]:
    """Deterministic test pairs for ``task`` (test split, seeded degradations).

    For inpainting, half the images use procedural damage and half NVIDIA masks; the
    split is decided by index parity so both mask families are equally represented.
    """
    items = []
    if task == "inpaint":
        procedural = RestorationPairs(
            PairDatasetConfig(
                task=task,
                split="test",
                patch_size=patch_size,
                limit=limit,
                seed=seed,
                nvidia_mask_prob=0.0,
            )
        )
        nvidia = RestorationPairs(
            PairDatasetConfig(
                task=task,
                split="test",
                patch_size=patch_size,
                limit=limit,
                seed=seed,
                nvidia_mask_prob=1.0,
            )
        )
        for i in range(len(procedural)):
            ds, kind = (nvidia, "nvidia") if i % 2 else (procedural, "procedural")
            s = ds[i]
            items.append(
                TestItem(i, _hwc(s["inp"]), _hwc(s["target"]), s["mask"][0].numpy() > 0.5, kind)  # type: ignore[arg-type,union-attr]
            )
        return items
    ds = RestorationPairs(
        PairDatasetConfig(
            task=task, split="test", patch_size=patch_size, limit=limit, seed=seed, **kwargs
        )
    )
    for i in range(len(ds)):
        s = ds[i]
        items.append(TestItem(i, _hwc(s["inp"]), _hwc(s["target"])))  # type: ignore[arg-type]
    return items


def score(pred: FloatImage, item: TestItem, task: str, device: torch.device) -> dict[str, float]:
    """All metrics for one prediction."""
    p = torch.from_numpy(pred).permute(2, 0, 1)[None].to(device).clamp(0, 1)
    t = torch.from_numpy(item.target).permute(2, 0, 1)[None].to(device)
    row = {
        "psnr": float(metrics.psnr(p, t)),
        "ssim": float(metrics.ssim(p, t)),
        "lpips": float(metrics.lpips_distance(p, t)),
    }
    if task == "colorize":
        row["ciede2000"] = float(metrics.ciede2000(p, t))
        row["colorfulness"] = float(metrics.colorfulness(p))
        row["colorfulness_gt"] = float(metrics.colorfulness(t))
    if task in ("inpaint", "denoise_inpaint") and item.mask is not None:
        m = torch.from_numpy(item.mask.astype(np.float32))[None, None].to(device)
        row["psnr_hole"] = float(metrics.masked_psnr(p, t, m))
    return row


def slugify(name: str) -> str:
    """Filesystem-safe directory name for a method label, e.g. ``swin2sr_fine_tuned``."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _write_png(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = img.astype(np.uint8) * 255 if img.dtype == bool else deg.to_uint8(img)
    Image.fromarray(data).save(path)


def save_example(
    examples_dir: Path, task: str, method: str, item: TestItem, pred: FloatImage
) -> None:
    """Write ``pred`` (and the item's input/target/mask, once) as PNGs for qualitative figures.

    Layout: ``examples_dir/<task>/<slug(method)>/<index>.png`` plus ``_input``, ``_target``
    and ``_mask`` directories, so a notebook can rebuild comparison grids without a GPU.
    """
    root = examples_dir / task
    name = f"{item.index:04d}.png"
    refs: dict[str, np.ndarray | None] = {
        "_input": item.inp,
        "_target": item.target,
        "_mask": item.mask,
    }
    for sub, img in refs.items():
        if img is not None and not (root / sub / name).exists():
            _write_png(img, root / sub / name)
    _write_png(pred, root / slugify(method) / name)


def load_examples(examples_dir: Path, task: str) -> dict[str, dict[int, FloatImage]]:
    """Inverse of :func:`save_example`: ``{method_slug: {image_index: image}}``."""
    out: dict[str, dict[int, FloatImage]] = {}
    for sub in sorted(p for p in (examples_dir / task).iterdir() if p.is_dir()):
        out[sub.name] = {
            int(f.stem): deg.to_float(np.asarray(Image.open(f))) for f in sorted(sub.glob("*.png"))
        }
    return out


def evaluate_task(
    task: str,
    items: list[TestItem],
    methods: dict[str, Method],
    device: torch.device,
    examples_dir: Path | None = None,
    n_examples: int = 0,
) -> pd.DataFrame:
    """Score every method on every item; one row per (method, image).

    Args:
        task: Task name (selects the extra metrics).
        items: Fixed test pairs, shared by every method.
        methods: Label -> callable mapping a sample dict to a prediction.
        device: Device for metric computation.
        examples_dir: If given, the first ``n_examples`` predictions per method are saved
            there as PNGs (see :func:`save_example`).
        n_examples: Number of predictions per method to save.

    Returns:
        Per-image metrics.
    """
    rows = []
    for name, method in methods.items():
        start = time.perf_counter()
        for k, item in enumerate(items):
            sample = {"inp": item.inp, "mask": item.mask, "index": item.index}
            pred = method(sample)
            assert pred.shape == item.target.shape, f"{name}: {pred.shape} vs {item.target.shape}"
            if examples_dir is not None and k < n_examples:
                save_example(examples_dir, task, name, item, pred)
            row: dict[str, Any] = {
                "task": task,
                "method": name,
                "image": item.index,
                **score(pred, item, task, device),
            }
            if item.mask is not None:
                row["mask_type"] = item.mask_type
                row["hole_fraction"] = float(item.mask.mean())
            rows.append(row)
        secs = (time.perf_counter() - start) / max(1, len(items))
        logger.info("%-16s %-24s %.3f s/image", task, name, secs)
        for row in rows[-len(items) :]:
            row["seconds_per_image"] = secs
    return pd.DataFrame(rows)


def paired_bootstrap(
    frame: pd.DataFrame,
    metric: str,
    method_a: str,
    method_b: str,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of (a - b) over images with a percentile bootstrap 95 % CI."""
    a = frame[frame["method"] == method_a].set_index("image")[metric]
    b = frame[frame["method"] == method_b].set_index("image")[metric]
    diff = (a - b.reindex(a.index)).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def summarise(frame: pd.DataFrame, metric_cols: list[str] | None = None) -> pd.DataFrame:
    """Mean ± std per method (rows ordered as they appear)."""
    cols = metric_cols or [
        c for c in ("psnr", "ssim", "lpips", "psnr_hole", "ciede2000", "colorfulness") if c in frame
    ]
    order = list(dict.fromkeys(frame["method"]))
    grouped = frame.groupby("method")[cols + ["seconds_per_image"]].agg(["mean", "std"])
    return grouped.loc[order]


def method_family(name: str) -> str:
    """``baseline``, ``zero_shot`` or ``fine_tuned`` from a method label."""
    if "fine-tuned" in name:
        return "fine_tuned"
    if "zero-shot" in name:
        return "zero_shot"
    return "baseline"


def mean_ci_table(
    frame: pd.DataFrame, metrics: list[str], n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Per-method mean with a percentile-bootstrap 95 % CI, in long format.

    Args:
        frame: Per-image results from :func:`evaluate_task`.
        metrics: Metric columns to summarise.
        n_boot: Bootstrap resamples.
        seed: Resampling seed.

    Returns:
        Columns ``method, family, metric, mean, lo, hi, n``; methods in first-seen order.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for method in dict.fromkeys(frame["method"]):
        sub = frame[frame["method"] == method]
        for metric in metrics:
            values = sub[metric].dropna().to_numpy()
            if len(values) == 0:
                continue
            boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
            rows.append(
                {
                    "method": method,
                    "family": method_family(method),
                    "metric": metric,
                    "mean": float(values.mean()),
                    "lo": float(np.percentile(boots, 2.5)),
                    "hi": float(np.percentile(boots, 97.5)),
                    "n": len(values),
                }
            )
    return pd.DataFrame(rows)


def paired_table(
    frame: pd.DataFrame, pairs: list[tuple[str, str]], metrics: list[str], n_boot: int = 2000
) -> pd.DataFrame:
    """Paired-bootstrap differences ``a - b`` for each (a, b) pair and metric.

    ``improves`` is True when the whole CI lies on the "better" side (above 0 for PSNR-like
    metrics, below 0 for those in :data:`LOWER_IS_BETTER`), i.e. the improvement is
    significant at the 5 % level; False when it lies on the worse side; None otherwise.
    """
    rows = []
    for a, b in pairs:
        for metric in metrics:
            if metric not in frame or frame.loc[frame["method"] == a, metric].isna().all():
                continue
            mean, lo, hi = paired_bootstrap(frame, metric, a, b, n_boot=n_boot)
            sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
            lo_s, hi_s = sorted((sign * lo, sign * hi))
            verdict: bool | None = True if lo_s > 0 else False if hi_s < 0 else None
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "metric": metric,
                    "diff": mean,
                    "lo": lo,
                    "hi": hi,
                    "improves": verdict,
                }
            )
    return pd.DataFrame(rows)


def classical_methods(task: str) -> dict[str, Method]:
    """The no-learning reference(s) for a task."""
    if task == "denoise":
        return {
            "noisy input": lambda s: s["inp"],
            "non-local means": lambda s: baselines.nlm_denoise(s["inp"]),
        }
    if task == "super_resolution":
        return {"bicubic": lambda s: baselines.bicubic_upscale(s["inp"])}
    if task == "colorize":
        return {"grey input": lambda s: s["inp"]}
    if task == "inpaint":
        return {"OpenCV Telea": lambda s: baselines.telea_inpaint(s["inp"], s["mask"])}
    raise ValueError(task)


def save(frame: pd.DataFrame, out_dir: Path, task: str) -> Path:
    """Write per-image results to ``out_dir/<task>.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{task}.csv"
    frame.to_csv(path, index=False)
    return path
