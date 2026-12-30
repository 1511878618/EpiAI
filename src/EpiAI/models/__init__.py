"""
EpiAI model zoo.

All model families are auto-imported so ``list_models()`` reflects the
full registry without additional imports::

    from EpiAI.models import get, list_models
    list_models()                          # → all 39+ models
    model = get("sf_auto_arima")(...)      # statsforecast backend
    model = get("xgb")(...)                # sklearn backend
"""

from __future__ import annotations

# Auto-import all model families to populate the registry
from contextlib import suppress

from . import (
    sklearn_models,  # noqa: F401 — XGB, LGBM, RF, SVR, LinearReg
    ts_models,  # noqa: F401 — built-in TS + 33 statsforecast
    tsfm,  # noqa: F401 — lazy, inference-only pretrained models
)
from .registry import get, list_models, register

with suppress(ImportError):
    from . import torch_models  # noqa: F401 — LSTM, TCN, Transformer, …


__all__ = ["register", "get", "list_models"]
