"""Pretrained, inference-only time-series foundation models.

No optional inference libraries or weights are loaded during registration.
"""

from pathlib import Path

import numpy as np

from EpiAI import config

from ..base import TSFMMixin
from ..registry import register


class TSFMAdapter(TSFMMixin):
    """Common weight download, validation and batching for zero-shot backends.

    Input: (time,), (time, targets), or (batch, time, targets).
    Output: (batch, horizon, targets), in the same units as the input.
    ``future_covariates`` contains BOTH historical and future values of the
    known-future channels: (batch, context_time + horizon, features).
    Independent batches do not imply joint multivariate forecasting.
    """

    model_id = ""
    model_name = ""
    family = ""
    target_dim_supported = 1
    exogenous_supported = False
    past_covariates_supported = False
    future_covariates_supported = False

    def __init__(
        self,
        *,
        model_path=None,
        revision="main",
        weights_dir=None,
        cache_dir=None,
        local_files_only=False,
        device="cpu",
        context_length=None,
        batch_size=16,
        num_samples=100,
        patch_size=32,
        frequency=1,
        trust_remote_code=False,
        clip_negative=False,
    ):
        for name, value in [
            ("batch_size", batch_size),
            ("num_samples", num_samples),
            ("patch_size", patch_size),
        ]:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if context_length is not None and (
            not isinstance(context_length, int)
            or isinstance(context_length, bool)
            or context_length < 1
        ):
            raise ValueError("context_length must be a positive integer")
        if frequency not in (0, 1, 2):
            raise ValueError("frequency must be TimesFM category 0, 1, or 2")
        self.model_path = Path(model_path).expanduser().resolve() if model_path else None
        self.weights_dir = Path(weights_dir or config.WEIGHTS_DIR).expanduser().resolve()
        self.cache_dir = Path(cache_dir or config.DOWNLOAD_DIR).expanduser().resolve()
        self.revision = revision
        self.local_files_only = local_files_only
        self.device = device
        self.context_length = context_length
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.frequency = frequency
        self.trust_remote_code = trust_remote_code
        self.clip_negative = clip_negative
        self._backend = None
        self._downloaded_path = None

    def download(self, local_dir=None):
        """Download a complete checkpoint; return its absolute local directory.

        Explicit model_path is never downloaded over. Otherwise HF resolves
        revision into its content-addressed cache, then materializes a separate
        per-revision weights directory. Failed/incomplete downloads are retried
        by HF on the next call; no directory-exists-as-complete shortcut.
        """
        if self.model_path is not None:
            if not self.model_path.is_dir():
                raise FileNotFoundError(self.model_path)
            return self.model_path
        try:
            from huggingface_hub import HfApi, snapshot_download
        except ImportError as exc:
            raise ImportError("Install EpiAI[tsfm] to download pretrained weights") from exc
        # A revision-specific directory prevents one revision overwriting another.
        import hashlib

        revision_key = hashlib.sha256(self.revision.encode()).hexdigest()[:12]
        destination = (
            Path(local_dir).expanduser().resolve()
            if local_dir
            else (self.weights_dir / self.model_name / revision_key)
        )
        import json
        import shutil

        marker = destination / ".epiai-checkpoint.json"

        def complete(files):
            return bool(files) and all(
                (destination / name).is_file() and (destination / name).stat().st_size == size
                for name, size in files.items()
            )

        if self.local_files_only:
            if not marker.is_file():
                raise FileNotFoundError(f"No verified offline checkpoint at {destination}")
            manifest = json.loads(marker.read_text())
            if (
                manifest["repo_id"] != self.model_id
                or manifest["revision"] != self.revision
                or not complete(manifest["files"])
            ):
                raise ValueError(f"Incomplete or mismatched offline checkpoint at {destination}")
        else:
            # Resolve a remote manifest before trusting HF's local fallback:
            # snapshot_download alone can return a partial cache on network failure.
            info = HfApi().model_info(self.model_id, revision=self.revision, files_metadata=True)
            files = {f.rfilename: f.size for f in info.siblings}
            if not files or any(size is None for size in files.values()):
                raise RuntimeError(f"Missing repository file metadata for {self.model_id}")
            if marker.is_file():
                same_commit = json.loads(marker.read_text()).get("commit") == info.sha
            else:
                # Adopt prior HF local-dir downloads only if every file's
                # cached commit matches the resolved manifest.
                metadata = [
                    destination / ".cache/huggingface/download" / (name + ".metadata")
                    for name in files
                ]
                same_commit = all(
                    p.is_file() and p.read_text().splitlines()[0] == info.sha for p in metadata
                )
            if not same_commit or not complete(files):
                path = snapshot_download(
                    repo_id=self.model_id,
                    revision=info.sha,
                    cache_dir=str(self.cache_dir),
                    max_workers=2,
                )
                if not all(
                    (Path(path) / name).is_file() and (Path(path) / name).stat().st_size == size
                    for name, size in files.items()
                ):
                    raise RuntimeError(f"Incomplete cached snapshot for {self.model_id}")
                shutil.copytree(path, destination, dirs_exist_ok=True)
            if not complete(files):
                raise RuntimeError(f"Incomplete checkpoint download at {destination}")
            destination.mkdir(parents=True, exist_ok=True)
            marker.write_text(
                json.dumps(
                    {
                        "repo_id": self.model_id,
                        "revision": self.revision,
                        "commit": info.sha,
                        "files": files,
                    },
                    indent=2,
                )
            )
        self._downloaded_path = destination
        return self._downloaded_path

    def load_weights(self):
        """Explicitly load weights, or let the first predict call do it lazily."""
        if self._backend is None:
            self._backend = self._load_backend()
        return self

    def _load_backend(self):
        if self.family == "timemoe" and not self.trust_remote_code:
            raise ValueError(
                "TimeMoE requires trust_remote_code=True; review the pinned checkpoint code first"
            )
        from .backends import BACKENDS

        backend_cls = BACKENDS[self.family]
        # Check optional libraries before starting a potentially large download.
        backend_cls.check_dependencies()
        path = self._downloaded_path or self.download()
        return backend_cls(self, path)

    @staticmethod
    def _array(value, name):
        a = np.asarray(value, dtype=np.float32)
        if a.ndim == 1:
            a = a[None, :, None]
        elif a.ndim == 2:
            a = a[None, :, :]
        if a.ndim != 3 or any(n == 0 for n in a.shape) or not np.isfinite(a).all():
            raise ValueError(f"{name} must be finite, nonempty (T,), (T,D), or (B,T,D)")
        return a

    def predict(self, context, horizon, *, past_covariates=None, future_covariates=None):
        """Zero-shot prediction; never fits a model, scaler, or covariate regressor.

        Covariates must have the same batch and original context lengths as y.
        Future-known channels include the historical part and H future rows.
        Missing values and unsupported factors are rejected, never dropped.
        """
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        y = self._array(context, "context")
        b, t, d = y.shape
        if self.target_dim_supported != "n" and d != self.target_dim_supported:
            raise ValueError(f"{self.model_name} supports only {self.target_dim_supported} targets")
        covariates = []
        for value, name, supported, length in [
            (past_covariates, "past_covariates", self.past_covariates_supported, t),
            (future_covariates, "future_covariates", self.future_covariates_supported, t + horizon),
        ]:
            if value is None:
                covariates.append(None)
                continue
            if not supported:
                raise ValueError(f"{self.model_name} does not support {name}")
            a = self._array(value, name)
            if a.shape[:2] != (b, length):
                raise ValueError(f"{name} must have batch={b}, time={length}")
            covariates.append(a)
        past, future = covariates
        keep = min(t, self.context_length) if self.context_length else t
        y = y[:, -keep:, :]
        past = past[:, -keep:, :] if past is not None else None
        future = future[:, -(keep + horizon) :, :] if future is not None else None
        if self.family == "timemoe" and keep + horizon > 4096:
            raise ValueError("TimeMoE context_length + horizon must not exceed 4096")
        if self.family == "timesfm" and keep > 512:
            raise ValueError(
                "TimesFM v1 supports at most 512 context steps; set context_length<=512"
            )
        self.load_weights()
        parts = []
        for start in range(0, b, self.batch_size):
            sl = slice(start, start + self.batch_size)
            part = np.asarray(
                self._backend.predict(
                    y[sl],
                    horizon,
                    past[sl] if past is not None else None,
                    future[sl] if future is not None else None,
                ),
                dtype=np.float32,
            )
            expected = (len(y[sl]), horizon, d)
            if part.shape != expected or not np.isfinite(part).all():
                raise RuntimeError(
                    f"Invalid {self.family} output: {part.shape}, expected finite {expected}"
                )
            parts.append(part)
        result = np.concatenate(parts)
        return np.maximum(result, 0) if self.clip_negative else result


# Parameter labels follow the paper, not an independent parameter recount.
# Moirai 1.0 is an explicit checkpoint choice; the paper did not pin revisions.
VARIANTS = {
    "timesfm_200m": ("timesfm", "google/timesfm-1.0-200m-pytorch"),
    "moirai_14m": ("moirai", "Salesforce/moirai-1.0-R-small"),
    "moirai_91m": ("moirai", "Salesforce/moirai-1.0-R-base"),
    "moirai_314m": ("moirai", "Salesforce/moirai-1.0-R-large"),
    "chronos_21m": ("chronos", "amazon/chronos-t5-mini"),
    "chronos_48m": ("chronos", "amazon/chronos-t5-small"),
    "chronos_205m": ("chronos", "amazon/chronos-t5-base"),
    "timemoe_50m": ("timemoe", "Maple728/TimeMoE-50M"),
    "timemoe_200m": ("timemoe", "Maple728/TimeMoE-200M"),
}

for _name, (_family, _repo) in VARIANTS.items():
    _multi = _family == "moirai"
    _class_name = "".join(s.capitalize() for s in _name.split("_")) + "Forecaster"
    _cls = type(
        _class_name,
        (TSFMAdapter,),
        {
            "__module__": __name__,
            "model_name": _name,
            "family": _family,
            "model_id": _repo,
            "target_dim_supported": "n" if _multi else 1,
            "exogenous_supported": _multi,
            "past_covariates_supported": _multi,
            "future_covariates_supported": _multi,
        },
    )
    globals()[_class_name] = register(_name)(_cls)


def download_models(names=None, **kwargs):
    """Download selected registered TSFMs (all nine by default), without loading.

    Returns {model_name: Path}. Raises on failure; callers doing long batch
    downloads can catch errors per model and retry/report them explicitly.
    """
    from ..registry import get

    names = list(VARIANTS) if names is None else names
    if isinstance(names, str):
        names = [names]
    paths = {}
    for name in names:
        cls = get(name)
        if cls.paradigm() != "tsfm":
            raise ValueError(f"{name} is not a TSFM")
        paths[name] = cls(**kwargs).download()
    return paths


__all__ = ["TSFMAdapter", "VARIANTS", "download_models"]
