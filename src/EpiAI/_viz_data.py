"""Shared column mapping and calendar checks for scientific figures."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .results import KEY, SCHEME, BacktestResult, fingerprint

_ALIASES = {
    "entity": ("region_id", "province"),
    "group": ("inputs",),
    "target_time": ("month", "time", "date"),
    "actual": ("y_true",),
    "prediction": ("y_pred",),
    "baseline": ("last_year",),
}


def _frame(frame, mapping, freq=None):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Provide a BacktestResult or a long-format pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names")
    df = frame.copy()
    for dest, source in mapping.items():
        if dest not in {*KEY, *SCHEME, "actual", "prediction", "baseline", "lower", "upper"}:
            raise ValueError(f"Unsupported column role {dest!r}")
        if source not in df:
            raise ValueError(f"Column {source!r} not found")
        df[dest] = frame[source]
    for col, choices in _ALIASES.items():
        if col not in df:
            found = next((k for k in choices if k in df), None)
            if found:
                df[col] = df[found]
    defaults = {
        "family": "default",
        "model": "model",
        "group": "default",
        "mode": "default",
        "step": 1,
        "target": "target",
        "entity": "series",
    }
    for name, default in defaults.items():
        if name not in df:
            df[name] = default
    for name in ("target_time", "prediction", "actual"):
        if name not in df:
            raise ValueError(f"Missing {name}. Use viz.from_frame to specify column names.")
    dates = df["target_time"]
    if isinstance(dates.dtype, pd.PeriodDtype):
        dates = dates.dt.to_timestamp()
    if pd.api.types.is_numeric_dtype(dates):
        raise ValueError("target_time must contain dates, not row numbers")
    df["target_time"] = dates = pd.to_datetime(dates)
    h = pd.to_numeric(df["step"])
    if not (h.ge(1) & h.mod(1).eq(0)).all():
        raise ValueError("step must contain positive integers")
    df["step"] = h.astype(int)
    if "as_of" not in df:
        if freq is None:
            unique_dates = dates.drop_duplicates().sort_values()
            if dates.dt.is_month_start.all():
                freq = "MS"
            elif len(unique_dates) >= 3:
                freq = pd.infer_freq(unique_dates)
            if freq is None:
                raise ValueError("Provide as_of or specify freq in viz.from_frame")
        offset = pd.tseries.frequencies.to_offset(freq)
        df["as_of"] = [t - int(step) * offset for t, step in zip(dates, h, strict=False)]
    else:
        if isinstance(df["as_of"].dtype, pd.PeriodDtype):
            df["as_of"] = df["as_of"].dt.to_timestamp()
        if pd.api.types.is_numeric_dtype(df["as_of"]):
            raise ValueError("as_of must contain dates, not numeric indices")
        df["as_of"] = pd.to_datetime(df["as_of"])
    for col in ("actual", "prediction", "baseline"):
        if col in df:
            df[col] = pd.to_numeric(df[col]).astype(float)
            if not np.isfinite(df[col]).all():
                raise ValueError(f"Missing or non-finite values in {col}")
    if df.empty or df[KEY + SCHEME].isna().any().any():
        raise ValueError("Empty predictions or missing keys")
    if (df.as_of >= df.target_time).any():
        raise ValueError("Each as_of must precede target_time")
    if df.duplicated(KEY + SCHEME).any():
        raise ValueError("Duplicate forecast keys. Identify each model, input group and mode.")
    if df.groupby(["entity", "target", "target_time"], observed=True).actual.nunique().gt(1).any():
        raise ValueError("Inconsistent observations for the same entity, target and date")
    return df.reset_index(drop=True)


def check_pairs(df):
    """Verify pairwise comparisons use identical entities, dates, leads and truth."""
    cols = KEY + ["actual"] + (["baseline"] if "baseline" in df else [])
    n = len(df.drop_duplicates(cols))
    if (
        df.duplicated(SCHEME + KEY).any()
        or not df.groupby(SCHEME, observed=True).size().eq(n).all()
    ):
        raise ValueError(
            "Cannot compare schemes with different calendars, observations or baselines"
        )


def _metadata(df):
    n = len(df.drop_duplicates(KEY))
    return {
        "records_per_scheme": n,
        "schemes": len(df.drop_duplicates(SCHEME)),
        "entity_col": "entity",
    }


def from_frame(frame, *, freq=None, **columns):
    """Convert a tidy prediction table into a BacktestResult.

    Supply the names of source columns, e.g. entity="city", target_time="date",
    prediction="rf", actual="cases". With no as_of, give freq for irregular
    samples. Month-start dates default to monthly observations.
    """
    df = _frame(frame, columns, freq)
    check_pairs(df)
    cols = KEY + ["actual"] + (["baseline"] if "baseline" in df else [])
    truth = df[cols].drop_duplicates().sort_values(KEY).to_csv(index=False, lineterminator="\n")
    meta = _metadata(df)
    meta.update(
        signature=fingerprint(truth),
        task=None,
        coverage="external",
        freq=freq,
        horizon=int(df.step.max()),
        targets=df.target.unique().tolist(),
        runs=[{"source": "frame", "columns": columns}],
    )
    return BacktestResult(df, meta)


def select(result, entity=None, target=None, group=None, models=None, mode=None, step=None):
    """Validate and filter records without modifying the source."""
    frame = result.predictions if isinstance(result, BacktestResult) else result
    df = _frame(frame, {})
    for col, value in [
        ("entity", entity),
        ("target", target),
        ("group", group),
        ("model", models),
        ("mode", mode),
        ("step", step),
    ]:
        if value is not None:
            options = [value] if pd.api.types.is_scalar(value) else list(value)
            missing = [item for item in options if not df[col].eq(item).any()]
            if missing:
                raise ValueError(f"No predictions for {col} {missing!r}")
            df = df.loc[df[col].isin(options)]
    if df.empty:
        raise ValueError("No predictions match the selection")
    if df.target.nunique() != 1:
        raise ValueError("Select one target explicitly with target=...")
    return df.reset_index(drop=True)


def scores(df):
    """Compute the package's standard metrics even for sparse region matrices."""
    chunks = []
    for _, g in df.groupby(SCHEME, observed=True, sort=False):
        chunks.append(BacktestResult(g, _metadata(g)).scores())
    return pd.concat(chunks, ignore_index=True)


def scheme_label(row):
    """Compact, unambiguous legend for a prediction scheme."""

    def value(name):
        return row[name] if isinstance(row, (dict, pd.Series)) else getattr(row, name)

    parts = [str(value("model"))]
    parts.extend(str(value(k)) for k in ("group", "mode") if value(k) not in ("default", "", None))
    return " / ".join(parts)
