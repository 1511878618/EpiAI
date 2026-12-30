"""环境与示例自检。导出模型后可用 python check_tutorial.py --models 检查 API。"""

import argparse
import json
import runpy
import sys
from copy import deepcopy
from importlib import import_module
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
print("Python", sys.version.split()[0], sys.executable)
try:
    import numpy as np
    import pandas as pd
    import xgboost
    from fastapi.testclient import TestClient

    import EpiAI
    from EpiAI import ForecastTask, InferencePipeline, ModelVault, get
    from EpiAI.risk import RiskScorer

    # 实际导入依赖，以便发现缺失的动态链接库或不兼容的版本。
    for dependency in ("pyarrow", "matplotlib", "ipykernel", "jupyterlab", "uvicorn"):
        import_module(dependency)
    if not all(callable(api) for api in (ModelVault, RiskScorer)):
        raise ImportError("ModelVault 或 RiskScorer 不可用")
except (ImportError, OSError) as exc:
    raise SystemExit(f"依赖加载失败，{exc}。请激活 epiai-tutorial，在教程目录执行 "
                     "python -m pip install -r requirements.txt") from exc


def check_setup():
    print("EpiAI", version("EpiAI"), EpiAI.__file__)
    print("XGBoost", xgboost.__version__, "pandas", pd.__version__)
    if version("EpiAI") != "0.9.0":
        print("版本信息与随包的 0.9.0 不一致，请核对实际导入路径。")
    for name in ("rf", "xgb", "linearreg"):
        get(name)
    if find_spec("torch") is not None:
        import torch
        get("tcn")
        print("可选的 TCN 扩展已启用，PyTorch", torch.__version__)
    else:
        print("基础配置可运行第 00 至 08 课，另装 PyTorch 可练习第 05 课的 TCN 扩展。")
    data = ROOT / "data" / "standard"
    city = ROOT / "examples" / "Shanghai_登革热.csv"
    for path in [city, ROOT / "examples/Shanghai_cases.csv", data / "dataset_card.json",
                 data / "chongmei_panel.parquet", ROOT / "examples/predict_request_登革热.json"]:
        if not path.is_file():
            raise SystemExit(f"缺少 {path.name}，请解压完整教程并保留子目录。")
    card = json.loads((data / "dataset_card.json").read_text(encoding="utf-8"))
    panel = pd.read_parquet(data / "chongmei_panel.parquet")
    if panel.shape != (card["rows"], card["columns"]):
        raise SystemExit("标准面板与数据说明不一致，请核对文件版本。")
    frame = pd.read_csv(city)
    if len(frame) != 204 or not {"cases","time","t2m_mean","tp_mean"}.issubset(frame):
        raise SystemExit("请检查随附上海示例，自己的数据请另存为新文件。")
    # 确认包内模型、CSV 读取和预测均可用。
    task = ForecastTask(data=str(city), time_col="time", target="cases", freq="MS",
                        lookback=12, horizon=3)
    vault = task.fit_full(["rf"], verbose=False, skip_on_error=False)
    result = vault.predict(horizon=3)
    if "rf" not in result or len(result) != 3 or not np.isfinite(result.rf).all():
        raise SystemExit("随机森林试算失败，请核对 Python 环境及依赖版本。")
    print(f"环境与数据检查通过。面板 {len(panel):,} 行，上海示例返回 3 个月预测。")


def check_models():
    # 通过进程内的测试客户端检查真实路由，不需要启动监听端口。
    service = runpy.run_path(str(ROOT / "08_serve.py"))
    with TestClient(service["app"]) as client:
        state = client.get("/health").json()
        if not state["models_loaded"]:
            raise SystemExit("未找到模型。请先运行 05 的第 5 节，确认 models/ 下有模型文件。")
        models = client.get("/models").raise_for_status().json()
        assert sorted(m["disease"] for m in models) == state["models_loaded"]
        for m in models:
            name = m["disease"]
            request = client.get(f"/models/{name}/example", params={"province": "广东"})
            payload = request.raise_for_status().json()
            assert len(payload["history"]) == m["lookback"]
            resp = client.post("/predict", json=payload).raise_for_status().json()
            last = pd.Period(payload["history"][-1]["month"], freq="M")
            assert resp["as_of"] == str(last)
            assert [p["month"] for p in resp["predictions"]] == [
                str(last + h) for h in range(1, m["horizon"] + 1)
            ]
            values = [p["value"] for p in resp["predictions"]]
            assert np.isfinite(values).all() and min(values) >= 0

            # 用同一历史窗口直接调用 EpiAI，核对 HTTP 层的字段转换。
            frame = pd.DataFrame(payload["history"]).rename(columns={"cases": name})
            model = InferencePipeline.load(ROOT / "models" / name / "model.zip")
            direct = model.predict(frame.assign(Province=payload["province"]))[0, :, 0].clip(min=0)
            np.testing.assert_allclose(values, direct, atol=0.00501, rtol=0)

            for field, value in [("month", payload["history"][0]["month"]),
                                 ("cases", -1), (m["features"][0], None)]:
                invalid = deepcopy(payload)
                invalid["history"][1][field] = value
                assert client.post("/predict", json=invalid).status_code == 422
            print(f"{name} 通过模型加载、逐月预测对照和异常输入检查。")

        if "登革热" in state["models_loaded"]:
            path = ROOT / "examples/predict_request_登革热.json"
            example = json.loads(path.read_text(encoding="utf-8"))
            client.post("/predict", json=example).raise_for_status()
            print("第 01 课的请求样例可直接用于 /predict。")


def check_data():
    """在内存中核对合成样例，不覆盖学习者的输出文件。"""
    from scipy.io import netcdf_file
    from templates.prepare import prepare
    raw = ROOT / "data/raw"
    for name in ("region_mapping.csv", "cases.csv", "stations.csv", "weather.csv", "grid_weights.csv",
                 "population.csv", "economy.csv", "economy.xlsx", "migration.csv", "geography.csv", "air.nc"):
        if not (raw / name).is_file():
            raise SystemExit(f"缺少合成练习文件 {name}，请在完整解压的教学目录运行。")
    try:
        table = pd.read_excel(raw / "economy.xlsx", sheet_name="年度经济")
    except ImportError as exc:
        raise SystemExit("请在基础环境执行 python -m pip install -r requirements.txt 并重启内核。") from exc
    assert len(table) == len(pd.read_csv(raw / "economy.csv"))
    with netcdf_file(raw / "air.nc", "r", mmap=False) as data:
        assert data.variables["pm25_ug_m3"].shape == (96, 2, 3)
    for name in ("T1", "T2", "T3", "T4"):
        result = prepare(name)
        ref = pd.read_csv(ROOT / "templates" / name / "expected.csv", dtype={"region_id":"string"})
        pd.testing.assert_frame_equal(result, ref, check_dtype=False, rtol=1e-8, atol=1e-9)
        print(name, result.shape, "通过")
    print("数据构建篇自检通过，11 个原始练习文件齐全，Excel、NetCDF 和四套模板可读。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="额外检查自己训练的模型和 API")
    parser.add_argument("--advanced", action="store_true", help="检查第 09 至 12 和 14 课环境")
    parser.add_argument("--data", action="store_true", help="检查 D01–D06 合成样例和四套模板")
    args = parser.parse_args()
    check_setup()
    if args.data:
        check_data()
    if args.advanced:
        if version("EpiAI") != "0.9.0":
            raise SystemExit("请先执行 python -m pip install -r requirements-advanced.txt")
        try:
            import torch

            from EpiAI.models import list_models

            for dependency in ("pmdarima", "statsmodels", "statsforecast", "lightgbm"):
                import_module(dependency)
            index = pd.read_csv(ROOT / "examples/model_catalog.csv")
            missing = set(index.model) - set(list_models())
            if missing:
                raise SystemExit(f"缺少注册名 {sorted(missing)}，请核对高级环境。")
            with torch.no_grad():
                pred = get("dlinear")(input_dim=3, lookback=12, horizon=3,
                                      target_dim=2)(torch.zeros(1, 12, 3))
            assert pred.shape == (1, 3, 2) and torch.isfinite(pred).all()
            assert len(pd.read_csv(ROOT / "examples/tsfm_backtest.csv")) == 408
            print("高级自检通过，63 个注册名、DLinear 双目标和第 14 课参考记录正常。")
        except (ImportError, OSError) as exc:
            raise SystemExit(f"{exc}。请在 epiai-advanced 环境安装 requirements-advanced.txt") from exc
    if args.models:
        check_models()
