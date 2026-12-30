"""Rolling evaluation driven by PipelineBundle indices, in original units."""

from copy import copy
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from inspect import signature as parameters_of
from time import perf_counter

import numpy as np
import pandas as pd

from .dataset import EntityTimeSplit, StandardScaler
from .inference import InferencePipeline
from .models.registry import get
from .results import BacktestResult, fingerprint
from .trainer import EpiAITrainer


def _label(entity):
    return "series" if entity is None else entity


def _split_settings(task):
    if isinstance(task.split, EntityTimeSplit):
        return [(key, str(start), str(test)) for key, (start, test) in task.split.split_map.items()]
    return vars(task.split)


def task_signature(task):
    cols = list(dict.fromkeys([task.time_col, *task.target, *task.features]))
    h = sha256()
    for key in task.entities:
        h.update(repr(key).encode())
        h.update(task.series(key)[cols].to_csv(index=False, lineterminator="\n").encode())
    return fingerprint(
        [
            h.hexdigest(),
            task.target,
            task.features,
            task.time_col,
            task.entity_col,
            task.freq,
            task.lookback,
            task.horizon,
            type(task.split).__name__,
            _split_settings(task),
        ]
    )


def calendar(task, coverage="complete", season=None):
    """Use exactly the target times that qualify for evaluation in each split."""
    if coverage not in ("complete", "first_step"):
        raise ValueError("Choose coverage='complete' or 'first_step'")
    steps = task.horizon if coverage == "complete" else 1
    if season is not None and (not isinstance(season, int) or season < steps):
        raise ValueError("season must cover all scored leads without future observations")
    bundle = task.build_bundle()
    index = bundle.evaluation_windows("full" if coverage == "complete" else coverage)[2]
    records = []
    for entity in task.entities:
        part = index if entity is None else index[index.entity == entity]
        if part.empty:
            raise ValueError(
                f"No eligible test origins for {entity!r}, check split and window lengths"
            )
        series = task.series(entity)
        dates = pd.DatetimeIndex(series[task.time_col])
        values = series[task.target].to_numpy(dtype=float)
        for row in part.sort_values("as_of").itertuples():
            t = dates.get_loc(row.first_target_time)
            times = tuple(dates[t : t + steps])
            if (
                not t
                or dates[t - 1] != row.as_of
                or times != row.target_times
                or len(times) != steps
            ):
                raise ValueError("Window dates do not match the original series")
            if season and t < season:
                raise ValueError(f"Insufficient history for seasonal baseline at {dates[t]}")
            for lead, stamp in enumerate(times):
                for j, target in enumerate(task.target):
                    record = {
                        "entity": _label(entity),
                        "as_of": row.as_of,
                        "target_time": stamp,
                        "step": lead + 1,
                        "target": target,
                        "actual": values[t + lead, j],
                    }
                    if season:
                        record["baseline"] = values[t + lead - season, j]
                    records.append(record)
    return pd.DataFrame(records)


def _bundle(task, columns, entity, standardize):
    selected = copy(task)
    selected.features = list(columns)
    if entity is not None:
        selected.data = task.series(entity)
        if isinstance(task.split, EntityTimeSplit):
            selected.split = EntityTimeSplit({entity: task.split.split_map[entity]})
        else:
            # Preserve the common time boundaries even for uneven panels.
            source = task.build_bundle()
            test = source.test_df[task.time_col].min()
            val = source.val_df
            start = val[task.time_col].min() if val is not None and len(val) else test
            selected.split = EntityTimeSplit({entity: (start, test)})
    if standardize:
        if task.transforms is not None:
            raise ValueError("Use either task transforms or standardize=True")
        selected.transforms = StandardScaler(columns=list(dict.fromkeys([*columns, *task.target])))
    bundle = selected.build_bundle()
    if not len(bundle.train_x):
        raise ValueError("No training windows, check training length and lookback")
    if entity is None and len(task.entities) > 1:
        train, val, test = bundle.train_df, bundle.val_df, bundle.test_df
        cuts = [p[task.time_col] for p in (train, val, test) if p is not None and len(p)]
        if any(x.max() >= y.min() for x, y in zip(cuts, cuts[1:], strict=False)):
            raise ValueError(
                "Overlapping split dates across entities. Use mode='local' or common boundaries"
            )
    return bundle


def _seed(seed):
    if seed is not None:
        import torch

        torch.manual_seed(seed)


def _sequence(model, paradigm, params, task, entity, starts, cols, context, seed):
    df = task.series(entity)
    y = df[task.target].to_numpy(float)
    if paradigm == "ts":
        if len(task.target) != 1 or cols != task.target:
            raise ValueError("Rolling statistical fits require one target and no future covariates")
        output = []
        for i in starts:
            fit = model(**params)
            fit.fit_sequence(y[:i, 0].copy())
            output.append(np.asarray(fit.forecast(task.horizon)).reshape(task.horizon, 1))
        return np.stack(output)
    length = task.lookback if context is None else context
    if not isinstance(length, int) or not 1 <= length <= min(starts):
        raise ValueError(f"Choose a context from 1 to {min(starts)} for {entity}")
    if not set(task.target).issubset(cols):
        raise ValueError("TSFM inputs must include past targets")

    def past(values):
        return np.stack([values[i - length : i] for i in starts]).astype(np.float32)

    extra = [c for c in cols if c not in task.target]
    kwargs = {}
    if extra:
        if not getattr(model, "past_covariates_supported", False):
            raise ValueError("This TSFM does not support past covariates")
        kwargs["past_covariates"] = past(df[extra].to_numpy())
    _seed(seed)
    return np.asarray(model.predict(past(y), horizon=task.horizon, **kwargs))


def backtest(
    task,
    models,
    *,
    mode,
    coverage,
    groups,
    season,
    clip_min,
    model_params,
    trainer_params,
    standardize,
    context,
    seed,
    keep_models,
):
    if isinstance(models, str):
        models = [models]
    if not models or len(set(models)) != len(models):
        raise ValueError("Supply distinct model names or a mapping of loaded TSFMs")
    if mode not in ("auto", "local", "pooled", "zero_shot"):
        raise ValueError("Unknown training mode")
    if groups is None:
        groups = {"default": task.features}
    if not groups:
        raise ValueError("At least one input group required")
    for label, cols in groups.items():
        if (
            not isinstance(label, str)
            or not label
            or not isinstance(cols, (list, tuple))
            or not cols
            or len(set(cols)) != len(cols)
            or not set(cols) <= set(task.features)
        ):
            raise ValueError(f"Choose distinct columns from task.features for group {label!r}")
    plan = calendar(task, coverage, season)
    steps = int(plan.step.max())
    source = task_signature(task)
    signature = fingerprint([source, coverage, season])
    blocks, timing, predictors, histories = [], [], {}, {}
    families = {"ts": "Stat", "sklearn": "ML", "torch": "DL", "tsfm": "TSFM"}
    settings = {
        "models": list(models),
        "groups": groups,
        "mode": mode,
        "seed": seed,
        "context": context,
        "standardize": standardize,
        "clip_min": clip_min,
        "trainer_params": trainer_params,
        "model_params": model_params,
        "transforms": str(task.transforms),
    }
    for name in models:
        loaded = isinstance(models, dict)
        model = models[name] if loaded else get(name)
        paradigm = model.paradigm()
        if loaded != (paradigm == "tsfm"):
            raise ValueError(
                "Use registered names for fitted models and a name: model mapping for loaded TSFMs"
            )
        policy = {"ts": "local", "tsfm": "zero_shot"}.get(paradigm)
        strategy = policy or ("pooled" if mode == "auto" else mode)
        if (policy and mode not in ("auto", policy)) or (not policy and mode == "zero_shot"):
            raise ValueError(f"Unsupported mode for {name}: {mode}")
        if policy and (task.transforms is not None or standardize):
            raise ValueError("Statistical and TSFM backtests use the original series")
        params = dict((model_params or {}).get(name, {}))
        if paradigm == "ts" and not params:
            params["season_length"] = task.freq_to_season_length()
        for group, cols in groups.items():
            scheme = {"family": families[paradigm], "model": name, "group": group, "mode": strategy}
            begin = perf_counter()
            fitted = {}
            for entity in task.entities:
                rows = plan.loc[plan.entity == _label(entity)].copy()
                origins = rows.as_of.drop_duplicates()
                if policy:
                    dates = pd.DatetimeIndex(task.series(entity)[task.time_col])
                    starts = dates.get_indexer(origins) + 1
                    preds = _sequence(
                        model, paradigm, params, task, entity, starts, list(cols), context, seed
                    )
                else:
                    owner = entity if strategy == "local" else None
                    if owner not in fitted:
                        bundle = _bundle(task, cols, owner, standardize)
                        if paradigm == "torch":
                            _seed(seed)
                        options = params.copy()
                        if (
                            paradigm == "sklearn"
                            and "input_feature_names" in parameters_of(model).parameters
                        ):
                            options.setdefault("input_feature_names", list(bundle.feature_names))
                        estimator = model(
                            input_dim=bundle.n_features,
                            lookback=task.lookback,
                            horizon=task.horizon,
                            target_dim=len(task.target),
                            **options,
                        )
                        trainer = EpiAITrainer(
                            estimator, **{"verbose": False, **(trainer_params or {})}
                        )
                        fit = trainer.fit(bundle)
                        fitted[owner] = fit
                        key = (name, group, strategy, owner)
                        if keep_models:
                            predictors[key] = InferencePipeline.from_train_result_with_bundle(
                                fit, bundle
                            )
                        if fit.history:
                            histories[key] = pd.DataFrame(fit.history)
                    fit = fitted[owner]
                    idx = fit.prediction_index
                    if entity is not None:
                        idx = idx[idx.entity == entity]
                    ordered = idx.set_index("as_of", verify_integrity=True).index.get_indexer(
                        origins
                    )
                    if (ordered < 0).any():
                        raise ValueError("Missing prediction origin")
                    preds = fit.predictions[idx.index.to_numpy()[ordered]]
                if preds.shape != (len(origins), task.horizon, len(task.target)):
                    raise ValueError(f"Unexpected forecast shape for {name}: {preds.shape}")
                flat = preds[:, :steps, :].reshape(-1)
                values = np.maximum(flat, clip_min) if clip_min is not None else flat
                blocks.append(rows.assign(**scheme, prediction=np.asarray(values, dtype=float)))
            timing.append(dict(**scheme, seconds=perf_counter() - begin))
    try:
        release = version("EpiAI")
    except PackageNotFoundError:
        release = None
    settings["epiai_version"] = release
    meta = {
        "signature": signature,
        "task": source,
        "entity_col": task.entity_col,
        "freq": task.freq,
        "time_col": task.time_col,
        "features": task.features,
        "split_type": type(task.split).__name__,
        "split": _split_settings(task),
        "coverage": coverage,
        "season": season,
        "horizon": task.horizon,
        "lookback": task.lookback,
        "targets": task.target,
        "records_per_scheme": len(plan),
        "schemes": len(timing),
        "runs": [settings],
    }
    return BacktestResult(
        pd.concat(blocks, ignore_index=True), meta, pd.DataFrame(timing), predictors, histories
    )
