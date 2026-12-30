"""Inference bridges to official APIs. Optional dependencies stay lazy.

Backend predict methods consume (B,T,D) and return (B,H,D).
No optimizers, fitting, external scalers, or learned covariate adapters.
"""

import importlib
from importlib.metadata import version
from pathlib import Path

import numpy as np


def _require(module, extra):
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(f"Install EpiAI[{extra}] in a compatible environment: {exc}") from exc


def _freeze(model):
    model.eval()
    model.requires_grad_(False)
    return model


class ChronosBackend:
    @staticmethod
    def check_dependencies():
        _require("chronos", "tsfm-chronos")

    def __init__(self, options, path):
        import torch
        from chronos import ChronosPipeline

        self.options = options
        self.model = ChronosPipeline.from_pretrained(
            str(path),
            device_map=options.device,
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        _freeze(self.model.model.model)

    def predict(self, y, horizon, past, future):
        import torch

        with torch.inference_mode():
            samples = (
                self.model.predict(
                    torch.as_tensor(y[..., 0]),
                    prediction_length=horizon,
                    num_samples=self.options.num_samples,
                )
                .cpu()
                .numpy()
            )
        return np.median(samples, axis=1)[..., None]


class MoiraiBackend:
    @staticmethod
    def check_dependencies():
        _require("uni2ts.model.moirai", "tsfm-moirai")

    def __init__(self, options, path):
        from uni2ts.model.moirai import MoiraiModule

        self.options = options
        self.module = _freeze(MoiraiModule.from_pretrained(str(path)).to(options.device))
        if options.patch_size not in self.module.patch_sizes:
            raise ValueError(f"patch_size must be one of {self.module.patch_sizes}")

    def predict(self, y, horizon, past, future):
        import torch
        from uni2ts.model.moirai import MoiraiForecast

        o = self.options
        b, t, d = y.shape
        model = MoiraiForecast(
            module=self.module,
            prediction_length=horizon,
            context_length=t,
            patch_size=o.patch_size,
            num_samples=o.num_samples,
            target_dim=d,
            feat_dynamic_real_dim=0 if future is None else future.shape[-1],
            past_feat_dynamic_real_dim=0 if past is None else past.shape[-1],
        ).to(o.device)
        model.eval()
        x = torch.as_tensor(y, device=o.device)
        cov = {}
        for a, key, mask in [
            (past, "past_feat_dynamic_real", "past_observed_feat_dynamic_real"),
            (future, "feat_dynamic_real", "observed_feat_dynamic_real"),
        ]:
            if a is not None:
                cov[key] = torch.as_tensor(a, device=o.device)
                cov[mask] = torch.ones_like(cov[key], dtype=torch.bool)
        with torch.inference_mode():
            samples = (
                model(
                    past_target=x,
                    past_observed_target=torch.ones_like(x, dtype=torch.bool),
                    past_is_pad=torch.zeros((b, t), dtype=torch.bool, device=o.device),
                    **cov,
                )
                .cpu()
                .numpy()
            )
        if d == 1:
            samples = samples[..., None]
        return np.median(samples, axis=1)


class TimesFMBackend:
    @staticmethod
    def check_dependencies():
        module = _require("timesfm", "tsfm-timesfm")
        if not hasattr(module, "TimesFmHparams"):
            raise ImportError("TimesFM v1 needs timesfm[torch]==1.3.0, not the 2.5/3.0 API")

    def __init__(self, options, path):
        self.options = options
        self.path = Path(path) / "torch_model.ckpt"
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.model = None
        self.signature = None

    def predict(self, y, horizon, past, future):
        import timesfm
        import torch

        o = self.options
        # TimesFM v1 requires patch-aligned context; checkpoint architecture is fixed.
        context_len = ((y.shape[1] + 31) // 32) * 32
        horizon_len = max(128, ((horizon + 127) // 128) * 128)
        signature = (context_len, horizon_len)
        if signature != self.signature:
            self.model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="cpu" if o.device == "cpu" else "gpu",
                    context_len=context_len,
                    horizon_len=horizon_len,
                    input_patch_len=32,
                    output_patch_len=128,
                    num_layers=20,
                    model_dims=1280,
                    use_positional_embedding=True,
                    per_core_batch_size=o.batch_size,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    version="torch",
                    path=str(self.path),
                ),
            )
            self.signature = signature
        with torch.inference_mode():
            point, _ = self.model.forecast(list(y[..., 0]), freq=[o.frequency] * len(y))
        return np.asarray(point)[:, :horizon, None]


class TimeMoEBackend:
    @staticmethod
    def check_dependencies():
        _require("transformers", "tsfm-timemoe")
        _require("accelerate", "tsfm-timemoe")
        if version("transformers") != "4.40.1":
            raise ImportError(
                "TimeMoE official generation API requires transformers==4.40.1; use a separate environment"
            )

    def __init__(self, options, path):
        import torch
        from transformers import AutoModelForCausalLM

        self.options = options
        self.model = _freeze(
            AutoModelForCausalLM.from_pretrained(
                str(path),
                device_map=options.device,
                torch_dtype=torch.float32,
                trust_remote_code=options.trust_remote_code,
                local_files_only=True,
            )
        )

    def predict(self, y, horizon, past, future):
        import torch

        x = torch.as_tensor(y[..., 0], device=self.model.device)
        mean = x.mean(dim=-1, keepdim=True)
        # Match official sample std for T>1, handle constant/one-point contexts.
        std = x.std(dim=-1, keepdim=True, correction=1 if x.shape[-1] > 1 else 0)
        std = std.clamp_min(1e-6)
        with torch.inference_mode():
            output = self.model.generate((x - mean) / std, max_new_tokens=horizon)
            pred = output[:, -horizon:] * std + mean
        return pred.cpu().numpy()[..., None]


BACKENDS = {
    "chronos": ChronosBackend,
    "moirai": MoiraiBackend,
    "timesfm": TimesFMBackend,
    "timemoe": TimeMoEBackend,
}
