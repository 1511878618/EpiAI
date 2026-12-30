"""Official API contracts with doubles (not real model validation)."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from EpiAI.models import get
from EpiAI.models.tsfm.backends import ChronosBackend, MoiraiBackend, TimeMoEBackend


def test_global_paths(monkeypatch, tmp_path):
    from EpiAI import config

    monkeypatch.setattr(config, "WEIGHTS_DIR", tmp_path / "weights")
    monkeypatch.setattr(config, "DOWNLOAD_DIR", tmp_path / "downloads")
    model = get("chronos_21m")()
    assert model.weights_dir == tmp_path / "weights"
    assert model.cache_dir == tmp_path / "downloads"
    assert get("chronos_21m")(weights_dir=tmp_path).weights_dir == tmp_path


def test_chronos_shapes(monkeypatch, tmp_path):
    class Pipeline:
        model = SimpleNamespace(model=torch.nn.Linear(1, 1))

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert kwargs["local_files_only"]
            return cls()

        def predict(self, x, prediction_length, num_samples):
            assert x.shape == (2, 8)
            return torch.ones((2, num_samples, prediction_length))

    monkeypatch.setitem(sys.modules, "chronos", SimpleNamespace(ChronosPipeline=Pipeline))
    backend = ChronosBackend(get("chronos_21m")(num_samples=3), tmp_path)
    assert backend.predict(np.ones((2, 8, 1)), 4, None, None).shape == (2, 4, 1)
    assert not next(backend.model.model.model.parameters()).requires_grad


@pytest.mark.parametrize("d", [1, 2])
def test_moirai_covariates(monkeypatch, tmp_path, d):
    class Module(torch.nn.Module):
        patch_sizes = (8, 16, 32)

        @classmethod
        def from_pretrained(cls, path):
            return cls()

    class Forecast(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def forward(self, **kwargs):
            assert kwargs["past_target"].shape == (2, 8, d)
            assert kwargs["feat_dynamic_real"].shape == (2, 12, 1)
            assert kwargs["past_feat_dynamic_real"].shape == (2, 8, 3)
            shape = (2, 3, 4) if d == 1 else (2, 3, 4, d)
            return torch.ones(shape)

    monkeypatch.setitem(
        sys.modules,
        "uni2ts.model.moirai",
        SimpleNamespace(MoiraiModule=Module, MoiraiForecast=Forecast),
    )
    backend = MoiraiBackend(get("moirai_14m")(num_samples=3), tmp_path)
    pred = backend.predict(np.ones((2, 8, d)), 4, np.ones((2, 8, 3)), np.ones((2, 12, 1)))
    assert pred.shape == (2, 4, d)


def test_timemoe_constant_context(monkeypatch, tmp_path):
    class Model(torch.nn.Module):
        device = "cpu"

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return cls()

        def generate(self, x, max_new_tokens):
            assert torch.isfinite(x).all()
            return torch.cat((x, torch.zeros((len(x), max_new_tokens))), dim=1)

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=Model))
    backend = TimeMoEBackend(get("timemoe_50m")(trust_remote_code=True), tmp_path)
    np.testing.assert_allclose(backend.predict(np.ones((2, 1, 1)) * 7, 3, None, None), 7)
