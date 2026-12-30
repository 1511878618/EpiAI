"""跨 Notebook 记住本次选课设置。数据、模型和评分均由 EpiAI 处理。"""

import json
import re
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from EpiAI import ForecastTask

INDEX = Path("outputs/practice/current.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def start_experiment(
    dataset, regions="all", features=None, weather=("temperature", "precipitation"), run="main"
):
    request = {
        "dataset": Path(dataset).as_posix(),
        "regions": regions,
        "features": features,
        "weather": list(weather),
        "run": run,
    }
    study = _open(**request)
    INDEX.parent.mkdir(exist_ok=True, parents=True)
    INDEX.write_text(
        json.dumps(
            {"request": request, "signature": study.signature}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    return study


def load_experiment():
    if not INDEX.exists():
        raise FileNotFoundError("先运行 P01，选定数据文件和地区。")
    config = json.loads(INDEX.read_text(encoding="utf-8"))
    study = _open(**config["request"])
    if study.signature != config["signature"]:
        raise ValueError("数据、设置或 EpiAI 版本已变动。请从 P01 重新运行。")
    return study


def _open(dataset, regions, features, weather, run):
    path = Path(dataset)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", run):
        raise ValueError("实验名可用英文、数字、短横线和下划线。")
    if features is not None and not isinstance(features, list):
        raise ValueError("FEATURES 应为列表或 None。")
    inputs = None if features is None else ["cases", *features]
    task = ForecastTask.from_dataset(
        path, entities=None if regions == "all" else regions, features=inputs
    )
    if (
        task.target != ["cases"]
        or task.freq != "MS"
        or task.entity_col != "region_id"
        or task.time_col != "time"
        or not 1 <= task.horizon <= 12
    ):
        raise ValueError("本练习需要 D06 的地区月表，预测长度为 1 至 12 个月。")
    if not (task.data.cases.ge(0) & task.data.cases.mod(1).eq(0)).all():
        raise ValueError("病例数应为非负整数。")
    cov = [c for c in task.features if c != "cases"]
    wx = [c for c in cov if c in weather]
    groups = {"A": ["cases"]}
    if wx:
        groups["B"] = ["cases", *wx]
    if set(cov) - set(wx):
        groups["C"] = ["cases", *cov]
    files = [
        task.dataset_card["file"],
        "dataset_card.json",
        "feature_dictionary.csv",
        "quality_report.csv",
    ]
    spec = [version("EpiAI"), run, task.entities, groups, [digest(path / f) for f in files]]
    signature = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    root = INDEX.parent / (run + "-" + signature[:12])
    root.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        task=task,
        root=root,
        groups=groups,
        signature=signature,
        areas=task.entities,
        card=task.dataset_card,
        H=task.horizon,
    )
