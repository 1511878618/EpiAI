"""四个入门模板的处理函数。每次都从输入 CSV 重新计算，不读取 expected.csv。"""
from pathlib import Path

import numpy as np
import pandas as pd


def read_table(path, cols):
    data = pd.read_csv(path, dtype={"region_id":"string"}, encoding="utf-8-sig")
    if set(data.columns) != set(cols) or data.empty:
        raise ValueError(f"{path.name} 需要有数据，且列名应为 {cols}")
    if "region_id" in cols:
        data["region_id"] = data.region_id.str.strip()
        if data.region_id.isna().any() or data.region_id.eq("").any():
            raise ValueError("地区编码不得留空")
    return data[cols].copy()


def numeric(frame, name, positive=False):
    v = pd.to_numeric(frame[name], errors="raise")
    if not np.isfinite(v.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} 含未知值或无穷大，不能自动当作零")
    if positive and (v <= 0).any():
        raise ValueError(f"{name} 必须大于零")
    if name in ("cases","precipitation") and (v < 0).any():
        raise ValueError(f"{name} 出现负值")
    if name in ("cases","population") and v.mod(1).ne(0).any():
        raise ValueError(f"{name} 必须是整数")
    frame[name] = v


def prepare(template, directory=None):
    """T1 单城病例，T2 单城气象，T3 多地区病例，T4 多地区加气象和年度人口。"""
    if template not in ("T1","T2","T3","T4"):
        raise ValueError("模板编号应为 T1、T2、T3 或 T4")
    folder = Path(directory) if directory is not None else Path(__file__).parent / template
    keys = ["region_id","time"] if template in ("T3","T4") else ["time"]
    df = read_table(folder / "cases.csv", keys + ["cases"])
    df["time"] = pd.to_datetime(df.time, format="%Y-%m", errors="raise")
    if df.time.isna().any() or df.duplicated(keys).any():
        raise ValueError("病例表有空月份或重复主键")
    numeric(df, "cases")
    df = df.sort_values(keys).reset_index(drop=True)
    # 使用共同时间轴，防止某个地区从中间才开始或提前结束。
    calendar = pd.date_range(df.time.min(), df.time.max(), freq="MS")
    series = df.groupby("region_id") if "region_id" in keys else [("单地区",df)]
    for area, part in series:
        if not pd.DatetimeIndex(part.time).equals(calendar):
            raise ValueError(f"{area} 的月份不完整，请核对各地共同起止月份和中间缺报")
    if template in ("T2","T4"):
        wx = read_table(folder / "weather.csv",keys + ["temperature","precipitation"])
        wx["time"] = pd.to_datetime(wx.time, format="%Y-%m", errors="raise")
        df = df.merge(wx, on=keys, how="outer", validate="one_to_one", indicator=True)
        if df["_merge"].ne("both").any():
            raise ValueError("气象表与病例表的地区、月份不完全一致")
        df = df.drop(columns="_merge")
        for col in ["temperature","precipitation"]:
            numeric(df,col)
    if template == "T4":
        pop = read_table(folder / "population.csv",["region_id","published_on","population"])
        pop["published_on"] = pd.to_datetime(pop.published_on, format="%Y-%m-%d", errors="raise")
        if pop.published_on.isna().any() or pop.duplicated(["region_id","published_on"]).any():
            raise ValueError("人口发布日期缺失或同地同日有多条发布")
        if set(pop.region_id) != set(df.region_id):
            raise ValueError("人口表地区与病例表不一致")
        numeric(pop,"population",positive=True)
        df["as_of"] = df.time + pd.offsets.MonthEnd(0)
        df = pd.merge_asof(df.sort_values("as_of"), pop.sort_values("published_on"),
                           left_on="as_of", right_on="published_on", by="region_id",
                           direction="backward")
        if df.population.isna().any() or (df.published_on > df.as_of).any():
            raise ValueError("月末尚无可用人口记录，请补足研究期开始前已发布的数据")
        df = df.drop(columns=["as_of","published_on"])
    df = df.sort_values(keys).reset_index(drop=True)
    df["time"] = df.time.dt.strftime("%Y-%m")
    return df


def reproduce(template, folder=None, compare=True):
    """校验模板。显式传入输入目录时，结果写入 custom，避免重跑示例时覆盖。"""
    directory = Path(folder) if folder is not None else Path(__file__).parent / template
    result = prepare(template, directory)
    if compare:
        expected = pd.read_csv(directory/"expected.csv", dtype={"region_id":"string"})
        pd.testing.assert_frame_equal(result,expected,check_dtype=False,rtol=1e-8,atol=1e-9)
    root = Path("outputs/D01")
    if folder is not None:
        root = root / "custom"
    path = root / (template + ".csv")
    path.parent.mkdir(exist_ok=True,parents=True)
    result.to_csv(path, index=False, encoding="utf-8-sig")
    return result
