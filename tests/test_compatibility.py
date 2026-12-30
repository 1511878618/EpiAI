"""Contracts used by published notebooks and serialized predictors."""

import importlib
import inspect
import pickle

import numpy as np
import pytest

import EpiAI
from EpiAI import get
from EpiAI.dataset.pipeline import PipelineBundle


def test_imports_used_by_earlier_examples():
    from EpiAI.inference import list_models as inference_models
    from EpiAI.task import DeploymentRuntime, list_models

    assert DeploymentRuntime is EpiAI.DeploymentRuntime
    assert inference_models is list_models is EpiAI.list_models
    assert PipelineBundle.get_X_series is PipelineBundle.get_x_series
    assert PipelineBundle.get_X_series_inverse is PipelineBundle.get_x_series_inverse


@pytest.mark.parametrize(
    "module, symbol",
    [
        ("models.sklearn_models.RF", "RandomForestForecaster"),
        ("models.ts_models.ARIMA", "AutoARIMAXRollingForecaster"),
        ("models.ts_models.ETS", "ETSForecaster"),
        ("models.torch_models.TimesNet", "TimesNetForecaster"),
        ("models.torch_models.Autoformer", "AutoformerForecaster"),
        ("layers.Conv_Blocks", "Inception_Block_V1"),
        ("layers.Embed", "DataEmbedding_wo_pos"),
        ("layers.Autoformer_EncDec", "my_Layernorm"),
    ],
)
def test_pickle_can_resolve_legacy_global(module, symbol):
    # Protocol 0 GLOBAL records the original module and class names verbatim.
    # These are hard-coded fixture names, never bytes read from the network.
    if module.startswith("layers."):
        pytest.importorskip("torch")
    path = "EpiAI." + module
    saved = f"c{path}\n{symbol}\n.".encode("ascii")
    cls = pickle.loads(saved)
    assert cls is getattr(importlib.import_module(path), symbol)
    assert cls is getattr(importlib.import_module(cls.__module__), cls.__name__)


def test_forecast_keywords_and_introspection():
    model = get("serfling")()
    model.fit_sequence(np.arange(36, dtype=float), X_train=None)
    np.testing.assert_allclose(model.forecast(3, X_future=None), model.forecast(3, x_future=None))
    assert "X_future" in inspect.signature(model.forecast).parameters
    with pytest.raises(TypeError, match="both"):
        model.forecast(3, X_future=None, x_future=None)


def test_masks_accept_original_keyword_arguments():
    pytest.importorskip("torch")
    from EpiAI.layers.utils.masking import TriangularCausalMask

    mask = TriangularCausalMask(B=2, L=5).mask
    assert tuple(mask.shape) == (2, 1, 5, 5)
    assert mask.equal(TriangularCausalMask(batch_size=2, length=5).mask)


@pytest.mark.parametrize("name", ["cnn", "timesnet", "autoformer"])
def test_original_network_entry_points(name):
    torch = pytest.importorskip("torch")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(7)
        network = get(name)(input_dim=2, target_dim=1, lookback=36, horizon=3)
        if name in {"cnn", "timesnet"}:
            network.reset_parameters()
        forecast = network.eval()(torch.randn(2, 36, 2))
        assert tuple(forecast.shape) == (2, 3, 1)
        assert torch.isfinite(forecast).all()


def test_lazy_alias_keeps_import_metadata():
    pytest.importorskip("torch")
    layer = importlib.import_module("EpiAI.layers.StandardNorm")
    assert importlib.util.find_spec(layer.__name__) is not None
    assert "Normalize" in getattr(layer, "__all__", dir(layer))
    assert layer.Normalize is importlib.import_module("EpiAI.layers.standard_norm").Normalize


def test_metadata_probe_does_not_import_optional_dependencies():
    from EpiAI._compat import _lazy_alias

    layer = _lazy_alias("EpiAI.layers.LegacyLayer", "missing_optional_backend")
    assert not hasattr(layer, "__file__")
    assert not hasattr(layer, "__path__")
    with pytest.raises(ModuleNotFoundError, match="missing_optional_backend"):
        _ = layer.SomeClass
