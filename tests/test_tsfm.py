"""TSFM contracts; test doubles never replace real integration checks."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from EpiAI.models import get, list_models
from EpiAI.trainer import EpiAITrainer

NAMES = [
    "timesfm_200m",
    "moirai_14m",
    "moirai_91m",
    "moirai_314m",
    "chronos_21m",
    "chronos_48m",
    "chronos_205m",
    "timemoe_50m",
    "timemoe_200m",
]


def test_registration_is_lazy():
    assert list_models("tsfm") == sorted(NAMES)
    for name in NAMES:
        model = get(name)()
        assert model.paradigm() == "tsfm"
        assert model._backend is None
    moirai = ["moirai_14m", "moirai_314m", "moirai_91m"]
    assert list_models("tsfm", exogenous=True) == moirai
    assert list_models("tsfm", target_dim="n") == moirai


@pytest.mark.parametrize("method", ["fit", "fit_full"])
def test_trainer_rejects_zero_shot(method):
    with pytest.raises(ValueError, match="inference-only"):
        getattr(EpiAITrainer(get("chronos_21m")()), method)(None)


def test_no_fit_on_model():
    with pytest.raises(NotImplementedError, match="inference-only"):
        get("chronos_21m")().fit(np.ones(12), np.ones(2))
    with pytest.raises(NotImplementedError, match="inference-only"):
        get("chronos_21m")().fit_sequence(np.ones(12))


def test_download_revision_and_local_path(monkeypatch, tmp_path):
    calls = []
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "weights.bin").write_bytes(b"real test bytes")

    def download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    class Api:
        def model_info(self, *args, **kwargs):
            return SimpleNamespace(
                sha="resolved-sha", siblings=[SimpleNamespace(rfilename="weights.bin", size=15)]
            )

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download, HfApi=Api)
    )
    model = get("chronos_48m")(revision="fixed-sha", cache_dir=tmp_path / "cache")
    destination = tmp_path / "weights"
    assert model.download(local_dir=destination) == destination
    assert calls[0]["repo_id"] == "amazon/chronos-t5-small"
    assert calls[0]["revision"] == "resolved-sha"
    assert calls[0]["cache_dir"] == str(tmp_path / "cache")
    assert "local_dir" not in calls[0]
    model.local_files_only = True
    assert model.download(local_dir=destination) == destination
    (destination / "weights.bin").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        model.download(local_dir=destination)
    # A partial new snapshot must not be filled by stale same-size files.
    import json

    marker = destination / ".epiai-checkpoint.json"
    old = json.loads(marker.read_text())
    old["commit"] = "old-sha"
    marker.write_text(json.dumps(old))
    (destination / "weights.bin").write_bytes(b"old stale bytes")
    (snapshot / "weights.bin").unlink()
    model.local_files_only = False
    with pytest.raises(RuntimeError, match="Incomplete cached snapshot"):
        model.download(local_dir=destination)
    assert json.loads(marker.read_text())["commit"] == "old-sha"
    offline = get("chronos_48m")(model_path=tmp_path, local_files_only=True)
    assert offline.download() == tmp_path
    assert len(calls) == 2


@pytest.mark.parametrize("name", NAMES)
def test_bad_inputs_fail_before_load(name):
    model = get(name)()
    for x, h in [(np.ones(12), 0), (np.array([1, np.nan]), 2), (np.empty(0), 2)]:
        with pytest.raises(ValueError):
            model.predict(x, horizon=h)
    if not name.startswith("moirai"):
        with pytest.raises(ValueError, match="covariates"):
            model.predict(np.ones(12), horizon=2, past_covariates=np.ones((12, 2)))
        with pytest.raises(ValueError, match="targets"):
            model.predict(np.ones((12, 2)), horizon=2)
    assert model._backend is None


def test_adapter_batching_and_context(monkeypatch):
    from EpiAI.models.tsfm import TSFMAdapter

    calls = []

    class Backend:
        def predict(self, y, horizon, past, future):
            calls.append(y.copy())
            return np.repeat(y[:, -1:, :], horizon, axis=1)

    monkeypatch.setattr(TSFMAdapter, "_load_backend", lambda self: Backend())
    model = get("chronos_21m")(context_length=4, batch_size=2)
    x = np.arange(30).reshape(3, 10, 1)
    out = model.predict(x, horizon=3)
    assert out.shape == (3, 3, 1)
    np.testing.assert_array_equal(out[:, 0, 0], x[:, -1, 0])
    assert [a.shape for a in calls] == [(2, 4, 1), (1, 4, 1)]
    assert model.predict(np.arange(10), horizon=1).shape == (1, 1, 1)


def test_covariate_alignment(monkeypatch):
    from EpiAI.models.tsfm import TSFMAdapter

    calls = []

    class Backend:
        def predict(self, y, horizon, past, future):
            calls.append((y, past, future))
            return np.zeros((len(y), horizon, y.shape[-1]))

    monkeypatch.setattr(TSFMAdapter, "_load_backend", lambda self: Backend())
    model = get("moirai_14m")(context_length=4)
    model.predict(
        np.ones((10, 2)),
        horizon=3,
        past_covariates=np.arange(20).reshape(10, 2),
        future_covariates=np.ones((13, 1)),
    )
    y, past, future = calls[0]
    assert y.shape == (1, 4, 2)
    assert past.shape == (1, 4, 2)
    assert future.shape == (1, 7, 1)
    np.testing.assert_array_equal(past[0], np.arange(20).reshape(10, 2)[-4:])
    with pytest.raises(ValueError, match="future_covariates"):
        model.predict(np.ones(10), horizon=3, future_covariates=np.ones((3, 1)))


def test_timemoe_requires_explicit_remote_code_consent(tmp_path):
    model = get("timemoe_50m")(model_path=tmp_path)
    with pytest.raises(ValueError, match="trust_remote_code"):
        model.predict(np.ones(12), horizon=2)
