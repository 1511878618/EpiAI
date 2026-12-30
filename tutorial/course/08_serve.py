"""08 用 FastAPI 调用 EpiAI 模型。

在运行 05 的同一 Python 环境执行 python 08_serve.py，打开
http://127.0.0.1:8000/docs 。新增或替换模型后，请重启服务。
"""

from __future__ import annotations

import json
import math
import re
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from EpiAI import InferencePipeline

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
DATASET = HERE / "data/standard/chongmei_panel.parquet"
REGISTRY: dict[str, dict] = {}


# 1. 启动时加载一次。只加载自己训练或来源可信的模型文件。
def load_models() -> None:
    REGISTRY.clear()
    for path in sorted(MODELS.glob("*/manifest.json")):
        model_path = path.with_name("model.zip")
        if not model_path.is_file():
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        disease = manifest["disease"]

        # 旧版清单把病例列也记入 features。统一后，features 只含外部特征。
        features = [c for c in manifest["features"] if c != disease]
        columns = [disease, *features]
        if manifest["model"] == "TCN" and find_spec("torch") is None:
            print(f"跳过 {disease}，缺少可选的 PyTorch。请看第 05 课。")
            continue
        inferer = InferencePipeline.load(model_path)
        if (manifest.get("input_columns", columns) != columns
                or inferer.feature_names != columns
                or inferer.target_names != [disease]
                or inferer.lookback != manifest["lookback"]
                or inferer.horizon != manifest["horizon"]):
            raise ValueError(f"{path} 与模型不匹配，请用 05 重新导出同一组文件")
        manifest.update(features=features, n_features=len(features), input_columns=columns)
        REGISTRY[disease] = {"inferer": inferer, "manifest": manifest}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield
    REGISTRY.clear()


app = FastAPI(title="EpiAI 官方实战教程 · 本地预测接口", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """进程可访问时，仍需确认目标疾病出现在 models_loaded 中。"""
    return {"status": "ok" if REGISTRY else "no_models", "models_loaded": sorted(REGISTRY)}


@app.get("/models")
def list_models() -> list[dict]:
    """查看模型所需的外部特征、历史长度和预测步数。"""
    keys = ("disease", "model", "combo", "features", "n_features", "lookback", "horizon",
            "train_period", "holdout_by_step", "mean_r_at_selection")
    return [{k: entry["manifest"].get(k) for k in keys} for entry in REGISTRY.values()]


# 2. 从面板生成示例。只有这个接口需要读取教程数据集。
@app.get("/models/{disease}/example")
def example(disease: str, province: str = "广东") -> dict:
    """把返回的 JSON 直接粘贴到 POST /predict。省份可填广东或 Guangdong。"""
    if disease not in REGISTRY:
        raise HTTPException(404, f"未加载 {disease}，已加载 {sorted(REGISTRY)}")
    manifest = REGISTRY[disease]["manifest"]
    panel = pd.read_parquet(DATASET)
    mask = (panel["Province"] == province) | (panel["province"] == province)
    rows = panel.loc[mask].sort_values("Year/Month").tail(manifest["lookback"])
    if rows.empty:
        raise HTTPException(404, f"数据集中不存在省份 {province}")
    history = rows[["Year/Month", *manifest["input_columns"]]].rename(
        columns={"Year/Month": "month", disease: "cases"}
    )
    history["month"] = pd.to_datetime(history["month"]).dt.strftime("%Y-%m")
    return {
        "disease": disease,
        "province": str(rows["province"].iloc[-1]),
        "history": history.to_dict(orient="records"),
        "note": "示例使用数据集最后一段历史。实际使用时请替换为自己的连续观测。",
    }


# 3. HTTP 统一用 cases 表示病例数。交给 EpiAI 前，恢复训练时的列名和顺序。
class PredictRequest(BaseModel):
    disease: str
    province: str = Field("", description="仅用于标注结果")
    history: list[dict] = Field(..., description="按月升序，每行含 month、cases 和所有外部特征")


def make_window(history: list[dict], manifest: dict) -> tuple[pd.DataFrame, pd.Period]:
    lookback = manifest["lookback"]
    if len(history) != lookback:
        raise HTTPException(422, f"需要连续 {lookback} 个月，收到 {len(history)} 行")
    fields = ["cases", *manifest["features"]]
    values = []
    last = None
    for i, row in enumerate(history, start=1):
        text = row.get("month")
        if not isinstance(text, str) or not re.fullmatch(r"(?!0000)[0-9]{4}-(0[1-9]|1[0-2])", text):
            raise HTTPException(422, f"第 {i} 行 month 须为 YYYY-MM，例如 2020-01")
        month = pd.Period(text, freq="M")
        if last is not None and month != last + 1:
            raise HTTPException(422, f"第 {i} 行应为 {last + 1}，收到 {text}")
        last = month

        numbers = []
        for field in fields:
            value = row.get(field)
            try:
                if isinstance(value, bool):
                    raise ValueError
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                raise HTTPException(422, f"第 {i} 行 {field} 缺失或非数值") from None
            if not math.isfinite(number) or abs(number) > float(np.finfo(np.float32).max) or (field == "cases" and number < 0):
                raise HTTPException(422, f"第 {i} 行 {field} 须在浮点数可用范围内，病例数须非负")
            numbers.append(number)
        values.append(numbers)
    return pd.DataFrame(values, columns=manifest["input_columns"]), last


# 4. 一个窗口生成一组预测。EpiAI 的输出轴依次为窗口、预测步、目标。
@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    """用单省的历史窗口预测未来各月的报告病例数。"""
    if req.disease not in REGISTRY:
        raise HTTPException(503, f"尚未加载 {req.disease}，请先用 05 导出模型，再重启服务")
    entry = REGISTRY[req.disease]
    manifest = entry["manifest"]
    window, last = make_window(req.history, manifest)
    window["Province"] = req.province or "single"
    predictions = np.asarray(entry["inferer"].predict(window))[0, :, 0]
    if len(predictions) != manifest["horizon"] or not np.isfinite(predictions).all():
        raise HTTPException(500, "模型输出长度异常或存在非有限值，请检查导出的模型")
    return {
        "disease": req.disease,
        "province": req.province,
        "model": manifest["model"],
        "combo": manifest["combo"],
        "as_of": str(last),
        "predictions": [
            {"month": str(last + step), "value": round(max(0.0, float(value)), 2)}
            for step, value in enumerate(predictions, start=1)
        ],
        "caveats": [
            "province 仅用于标注，模型使用历史病例与外部特征。",
            "输出为月报告病例数的估计值，负值截为零，保留两位小数。",
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
