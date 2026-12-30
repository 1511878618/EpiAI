"""Time-series statistical forecasting models (ARIMA, ETS, Serfling, …).

Includes built-in models + statsforecast backends.
"""

from __future__ import annotations

# StatsForecast backends (33 models) — registered when this module loads
# noinspection PyUnresolvedReferences
from EpiAI._compat import legacy_modules

from . import statsforecast_bundle  # noqa: F401
from .arima_model import AutoARIMAXRollingForecaster
from .bsts import BSTSForecaster
from .ets_model import ETSForecaster
from .prophet import ProphetForecaster
from .serfling import SerflingForecaster
from .stlm import STLMARIMAForecaster

__all__ = [
    "AutoARIMAXRollingForecaster",
    "ETSForecaster",
    "SerflingForecaster",
    "ProphetForecaster",
    "STLMARIMAForecaster",
    "BSTSForecaster",
]

legacy_modules(__name__, {"ARIMA": "arima_model", "ETS": "ets_model"})
