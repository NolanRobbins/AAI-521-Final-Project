"""Tests for pretrained model loader behavior."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn

from restoration.models import loaders


def test_load_drunet_reads_legacy_checkpoint_explicitly(
    tmp_path: Path, monkeypatch: Any
) -> None:
    weights = tmp_path / "drunet.pth"
    weights.touch()
    state_dict = {"weight": torch.tensor([1.0])}
    loaded: dict[str, Any] = {}

    def fake_torch_load(
        path: Path, *, map_location: str, weights_only: bool
    ) -> dict[str, torch.Tensor]:
        loaded.update(path=path, map_location=map_location, weights_only=weights_only)
        return state_dict

    class FakeDRUNet(nn.Module):
        def __init__(
            self, *, in_channels: int, out_channels: int, pretrained: None, device: str
        ) -> None:
            super().__init__()
            self.loaded_state: dict[str, torch.Tensor] | None = None

        def load_state_dict(
            self, state: dict[str, torch.Tensor], *, strict: bool
        ) -> None:
            loaded["strict"] = strict
            self.loaded_state = state

    deepinv = ModuleType("deepinv")
    models = ModuleType("deepinv.models")
    models.DRUNet = FakeDRUNet  # type: ignore[attr-defined]
    deepinv.models = models  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deepinv", deepinv)
    monkeypatch.setitem(sys.modules, "deepinv.models", models)
    monkeypatch.setattr(loaders, "model_path", lambda name: tmp_path)
    monkeypatch.setattr(torch, "load", fake_torch_load)

    model = loaders.load_drunet(torch.device("cpu"))

    assert loaded == {
        "path": weights,
        "map_location": "cpu",
        "weights_only": False,
        "strict": True,
    }
    assert isinstance(model, FakeDRUNet)
    assert model.loaded_state is state_dict
