"""Read a portable panel with declarative columns, split and optional checks."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from .dataset import EntityTimeSplit, TimeSplit, validate_panel


def read_dataset(directory, entities=None, features=None):
    root = Path(directory).resolve()
    card = json.loads((root / "dataset_card.json").read_text(encoding="utf-8-sig"))
    time, key = card["time_col"], card["entity_col"]
    targets = card["targets"]
    inputs = card.get("input_columns", targets)
    cols = inputs if features is None else features
    if (
        not isinstance(cols, (list, tuple))
        or not cols
        or len(set(cols)) != len(cols)
        or not set(cols).issubset(inputs)
    ):
        raise ValueError(f"Choose distinct input columns from {inputs}")
    path = (root / card["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Panel must be inside the dataset directory")
    expected = card.get("provenance", {}).get("panel_sha256")
    if expected and sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Panel checksum does not match dataset_card.json")
    if path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype={key: str}, keep_default_na=False)
    else:
        raise ValueError("Expected CSV or Parquet")
    for field, size in zip(("rows", "columns"), frame.shape, strict=False):
        if card.get(field, size) != size:
            raise ValueError(f"Unexpected number of {field}")
    dictionary = root / "feature_dictionary.csv"
    if dictionary.exists():
        fields = pd.read_csv(dictionary, keep_default_na=False)
        names = fields["column"]
        if "used_as_input" in fields:
            selected = names[fields.used_as_input.astype(str).str.lower().isin(["true", "1"])]
            if set(selected) != set(inputs):
                raise ValueError("Input columns disagree with the feature dictionary")
        if not names.is_unique or set(names) != set(frame):
            raise ValueError("Feature dictionary does not match panel")
    frame = validate_panel(
        frame,
        time_col=time,
        entity_col=key,
        target_cols=targets,
        feature_cols=cols,
        freq=card.get("freq"),
    )
    ids = frame[key].unique().tolist()
    if len(ids) != card.get("entities", len(ids)):
        raise ValueError("Entity count does not match panel")
    if entities is None:
        entities = ids
    if (
        not isinstance(entities, (list, tuple))
        or not entities
        or len(set(entities)) != len(entities)
        or not set(entities).issubset(ids)
    ):
        raise ValueError(f"Choose distinct entities from {ids[:12]}")
    quality = root / "quality_report.csv"
    if quality.exists():
        report = pd.read_csv(quality, dtype={key: str}, keep_default_na=False).set_index(key)
        if (
            not report.index.is_unique
            or set(report.index) != set(map(str, ids))
            or ("status" in report and not report.status.eq("PASS").all())
        ):
            raise ValueError("Quality report contains failed or inconsistent entities")
        boundaries = {}
        for entity, part in frame.groupby(key, observed=True):
            row = report.loc[str(entity)]
            start, test = pd.Timestamp(row.val_start), pd.Timestamp(row.test_start)
            dates = pd.DatetimeIndex(part[time])
            a, b = dates.searchsorted([start, test])
            if not (0 < a < b < len(dates) and dates[a] == start and dates[b] == test):
                raise ValueError(f"Invalid split dates for {entity}")
            for label, count in {
                "months": len(dates),
                "train_months": a,
                "val_months": b - a,
                "test_months": len(dates) - b,
            }.items():
                if label in row and row[label] != count:
                    raise ValueError(f"Inconsistent {label} for {entity}")
            for field, stamp in [("start", dates[0]), ("end", dates[-1])]:
                if field in row and pd.Timestamp(row[field]) != stamp:
                    raise ValueError(f"Inconsistent {field} for {entity}")
            if entity in entities:
                boundaries[entity] = (start, test)
        split = EntityTimeSplit(boundaries)
    else:
        split = TimeSplit(train_ratio=card["split"]["train"], val_ratio=card["split"]["val"])
    data = frame.loc[frame[key].isin(entities)].reset_index(drop=True)
    return (
        {
            "data": data,
            "time_col": time,
            "entity_col": key,
            "freq": card.get("freq"),
            "target": targets,
            "features": list(cols),
            "split": split,
            "lookback": card["window"]["lookback"],
            "horizon": card["window"]["horizon"],
        },
        card,
    )
