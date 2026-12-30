"""Portable backtest results. Loading an export never deserializes models."""

import json
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

SCHEME = ["family", "model", "group", "mode"]
KEY = ["entity", "as_of", "target_time", "step", "target"]


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return sha256(data.encode()).hexdigest()


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


@dataclass
class BacktestResult:
    """Tidy predictions, configuration, elapsed seconds and optional live predictors.

    A model/group/mode must cover each calendar entry exactly once. Prediction
    intervals are not used. In-memory predictors are deliberately excluded
    from exports, use InferencePipeline.save to keep a fitted model.
    """

    predictions: pd.DataFrame
    metadata: dict
    timing: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictors: dict = field(default_factory=dict)
    histories: dict = field(default_factory=dict)

    def __post_init__(self):
        self.validate()

    def validate(self):
        df = self.predictions
        if df.empty or df.duplicated(SCHEME + KEY).any():
            raise ValueError("Empty or duplicate predictions")
        truth = ["actual"] + (["baseline"] if "baseline" in df else [])
        if not np.isfinite(df[truth + ["prediction"]].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite forecast or observation")
        if (
            df[SCHEME + KEY].isna().any().any()
            or (df.as_of >= df.target_time).any()
            or (df.step < 1).any()
        ):
            raise ValueError("Missing keys or invalid forecast dates")
        expected = self.metadata["records_per_scheme"]
        counts = df.groupby(SCHEME, dropna=False, observed=True).size()
        if (
            not counts.eq(expected).all()
            or len(df.drop_duplicates(KEY + truth)) != expected
            or len(counts) != self.metadata["schemes"]
        ):
            raise ValueError("Forecast calendars or observations do not match")
        if not self.timing.empty:
            measured = self.timing.set_index(SCHEME).index
            if not measured.is_unique or not measured.isin(counts.index).all():
                raise ValueError("Timing rows must refer to distinct forecast schemes")
        return self

    def scores(self, by=("entity", "step", "target")):
        """Per-scheme errors. sMAPE(0,0)=0. Undefined r or relative gain is NaN."""
        self.validate()
        by = [by] if isinstance(by, str) else list(by)
        key = self.metadata.get("entity_col")
        alias = key and key != "entity" and key in by and key not in self.predictions
        cols = list(dict.fromkeys(SCHEME + ["entity" if alias and c == key else c for c in by]))
        rows = []
        for labels, g in self.predictions.groupby(cols, sort=True, dropna=False, observed=True):
            a, p = g.actual.to_numpy(float), g.prediction.to_numpy(float)
            ae, scale = np.abs(a - p), np.abs(a) + np.abs(p)
            r = np.corrcoef(a, p)[0, 1] if np.ptp(a) and np.ptp(p) else np.nan
            row = dict(zip(cols, labels, strict=False))
            row.update(
                n=len(g),
                mae=ae.mean(),
                rmse=np.sqrt(np.mean(ae**2)),
                smape=np.mean(200 * ae / np.where(scale, scale, 1)),
                r=r,
            )
            if "baseline" in g:
                base = np.abs(a - g.baseline.to_numpy(float)).mean()
                row.update(
                    baseline_mae=base,
                    gain=base - ae.mean(),
                    gain_pct=100 * (base - ae.mean()) / base if base else np.nan,
                )
            rows.append(row)
        return pd.DataFrame(rows).rename(columns={"entity": key} if alias else {})

    @classmethod
    def combine(cls, results):
        """Join independent runs only if data, splits, dates and observations agree."""
        runs = list(results)
        if not runs:
            raise ValueError("At least one result required")
        meta = runs[0].metadata.copy()
        for run in runs:
            run.validate()
            if run.metadata["signature"] != meta["signature"]:
                raise ValueError("Different tasks, coverage or baseline")
        meta["runs"] = [config for run in runs for config in run.metadata["runs"]]
        meta["schemes"] = sum(run.metadata["schemes"] for run in runs)

        def stack(attr):
            tables = [getattr(run, attr) for run in runs if not getattr(run, attr).empty]
            return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

        def merge(attr):
            return {k: v for run in runs for k, v in getattr(run, attr).items()}

        return cls(
            stack("predictions"), meta, stack("timing"), merge("predictors"), merge("histories")
        )

    def export(self, directory):
        """Write UTF-8 CSVs and a manifest with checksums. No weights or pickle."""
        self.validate()
        root = Path(directory)
        root.mkdir(exist_ok=True, parents=True)
        hashes = {}
        for name, table in (
            ("predictions.csv", self.predictions),
            ("scores.csv", self.scores()),
            ("timing.csv", self.timing),
        ):
            if table.empty:
                continue
            table.to_csv(root / name, index=False, encoding="utf-8-sig")
            hashes[name] = checksum(root / name)
        meta = dict(
            self.metadata, files=hashes, format=1, entity_type=self.predictions.entity.dtype.kind
        )
        (root / "manifest.json").write_text(
            json.dumps(meta, ensure_ascii=False, default=str, indent=2), encoding="utf-8"
        )
        return root

    @classmethod
    def load(cls, directory, *, signature=None, task=None):
        """Verify an exported result, optionally requiring a specific task signature."""
        root = Path(directory)
        meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if meta.pop("format") != 1 or signature is not None and signature != meta["signature"]:
            raise ValueError("Unexpected result format or task signature")
        if task is not None and task.signature != meta["task"]:
            raise ValueError("Input data or split changed since the backtest")
        files = meta.pop("files")
        for name in ("predictions.csv", "scores.csv", "timing.csv"):
            if name == "timing.csv" and name not in files:
                continue
            if files.get(name) != checksum(root / name):
                raise ValueError(f"Checksum mismatch for {name}")
        dtypes = dict.fromkeys(SCHEME + ["target"], str)
        kind = meta.pop("entity_type")
        dtypes["entity"] = {"i": int, "u": "uint64", "f": float}.get(kind, str)
        df = pd.read_csv(
            root / "predictions.csv",
            parse_dates=["as_of", "target_time"],
            keep_default_na=False,
            dtype=dtypes,
            float_precision="round_trip",
        )
        timing = (
            pd.read_csv(
                root / "timing.csv", keep_default_na=False, dtype=dict.fromkeys(SCHEME, str)
            )
            if "timing.csv" in files
            else pd.DataFrame()
        )
        result = cls(df, meta, timing)
        if task is not None:
            expected = task.calendar(coverage=meta["coverage"], season=meta["season"])
            cols = [*KEY, "actual"] + (["baseline"] if meta["season"] else [])
            actual = df.drop_duplicates(KEY)
            try:
                pd.testing.assert_frame_equal(
                    actual[cols].sort_values(KEY).reset_index(drop=True),
                    expected[cols].sort_values(KEY).reset_index(drop=True),
                    check_dtype=False,
                    check_exact=True,
                )
            except (AssertionError, KeyError) as exc:
                raise ValueError(
                    "Forecast calendar or actual observations differ from task"
                ) from exc
        return result

    def plot_predictions(self, **kwargs):
        """Observed, baseline and model predictions on one common timeline. See EpiAI.viz.plot_predictions."""
        from .viz import plot_predictions

        return plot_predictions(self, **kwargs)

    def plot_comparison(self, **kwargs):
        """Compare multiple forecasts for the same observations. See EpiAI.viz.plot_comparison."""
        from .viz import plot_comparison

        return plot_comparison(self, **kwargs)

    def plot_ranking(self, **kwargs):
        """Compare mean errors across matched region and step cells. See EpiAI.viz.plot_ranking."""
        from .viz import plot_ranking

        return plot_ranking(self, **kwargs)

    def plot_horizon(self, **kwargs):
        """Show error by forecast lead. See EpiAI.viz.plot_horizon."""
        from .viz import plot_horizon

        return plot_horizon(self, **kwargs)

    def plot_feature_gain(self, **kwargs):
        """Show matched absolute error reduction relative to a reference group. See EpiAI.viz.plot_feature_gain."""
        from .viz import plot_feature_gain

        return plot_feature_gain(self, **kwargs)

    def plot_learning_curve(self, **kwargs):
        """View in-memory training history, selecting key when needed. See EpiAI.viz.plot_learning_curve."""
        from .viz import plot_learning_curve

        return plot_learning_curve(self, **kwargs)

    def plot_scatter(self, **kwargs):
        """Compare observed and predicted values with the identity line. See EpiAI.viz.plot_scatter."""
        from .viz import plot_scatter

        return plot_scatter(self, **kwargs)

    def plot_residuals(self, **kwargs):
        """Show signed errors on target dates. See EpiAI.viz.plot_residuals."""
        from .viz import plot_residuals

        return plot_residuals(self, **kwargs)

    def plot_peak_error(self, **kwargs):
        """Compare errors at the observed peak or offsets of peak dates. See EpiAI.viz.plot_peak_error."""
        from .viz import plot_peak_error

        return plot_peak_error(self, **kwargs)

    def plot_heatmap(self, **kwargs):
        """Display regional or lead-specific error matrices. See EpiAI.viz.plot_heatmap."""
        from .viz import plot_heatmap

        return plot_heatmap(self, **kwargs)

    def plot_map(self, boundary=None, **kwargs):
        """Show a regional metric on a boundary file or a dot chart. See EpiAI.viz.plot_map."""
        from .viz import plot_map

        return plot_map(self, boundary=boundary, **kwargs)

    def plot_evaluation(self, **kwargs):
        """Build a three-panel scientific summary. See EpiAI.viz.plot_evaluation."""
        from .viz import plot_evaluation

        return plot_evaluation(self, **kwargs)

    def export_figures(self, directory, **kwargs):
        """Write figures and their source records without retraining."""
        from .viz import export_figures

        return export_figures(self, directory, **kwargs)
