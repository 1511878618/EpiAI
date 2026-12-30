"""D01–D06 共用路径、地区对照和地区月表的输入输出。修改配置后重启内核。"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

RAW = Path("data/raw")
PROC = Path("data/processed")
STANDARD = Path("data/standard/my_dataset")
START = pd.Timestamp("2013-01-01")
END = pd.Timestamp("2020-12-31")
SYNTHETIC = True
KEY = ["region_id", "time"]


def read_regions():
    """以文本读取编码，包括可能出现的前导零。每个编码只有一行。"""
    regions = pd.read_csv(RAW / "region_mapping.csv", dtype="string", encoding="utf-8-sig")
    columns = ["region_id", "name_zh", "name_en", "short_name"]
    regions = regions[columns].apply(lambda col: col.str.strip())
    if regions.empty or regions.isna().any().any() or regions.eq("").any().any():
        raise ValueError("地区对照表为空或存在空值")
    if not regions.region_id.is_unique:
        raise ValueError("地区编码重复，请先确定空间尺度与区划版本。")
    return regions


def alias_table(regions):
    long = regions.melt(id_vars="region_id", value_vars=["name_zh","name_en","short_name"],
                        value_name="alias")[["region_id","alias"]]
    long = pd.concat([long, regions[["region_id"]].assign(alias=regions.region_id)])
    long["alias"] = long.alias.astype("string").str.strip().str.casefold()
    long = long.drop_duplicates()
    duplicated = long.loc[long.alias.duplicated(keep=False), "alias"]
    if not duplicated.empty:
        raise ValueError(f"同一别名对应多个编码，请增加上级地区信息 {duplicated.tolist()[:4]}")
    return long.set_index("alias")["region_id"].astype("string")


def normalize_region(series):
    lookup = alias_table(read_regions())
    key = series.astype("string").str.strip().str.casefold()
    out = key.map(lookup).astype("string")
    if out.isna().any():
        raise ValueError(f"地区未匹配，请检查对照表 {series[out.isna()].drop_duplicates().tolist()[:5]}")
    return out


def skeleton():
    if START.day != 1 or not END.is_month_end or END < START:
        raise ValueError("START 必须是月初，END 必须是月末，并按时间先后排列")
    idx = pd.MultiIndex.from_product([read_regions().region_id,
                                     pd.date_range(START, END, freq="MS")], names=KEY)
    base = idx.to_frame(index=False)
    base["region_id"] = base.region_id.astype("string")
    return base.sort_values(KEY).reset_index(drop=True)


def check_keys(df, base=None):
    """两侧键集必须完全相同，防止内连接漏行、重复键扩行和意外多行。"""
    if base is None:
        base = skeleton()
    if not df.columns.is_unique or df[KEY].isna().any().any():
        raise ValueError("列名重复或主键缺失")
    if df.duplicated(KEY).any():
        raise ValueError(f"重复地区月 {df.loc[df.duplicated(KEY, False), KEY].head(3).to_dict('records')}")
    observed = pd.MultiIndex.from_frame(df[KEY])
    wanted = pd.MultiIndex.from_frame(base[KEY])
    if not observed.is_unique or not wanted.is_unique or len(observed)!=len(wanted) or not wanted.isin(observed).all():
        raise ValueError(f"地区月份不全或多余。缺 {wanted.difference(observed).tolist()[:3]}，多 {observed.difference(wanted).tolist()[:3]}")


def save_monthly(df, filename, base=None):
    check_keys(df, base)
    PROC.mkdir(parents=True, exist_ok=True)
    out = df.sort_values(KEY).copy()
    out["time"] = out.time.dt.strftime("%Y-%m")
    path = PROC / filename
    out.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    return path


def load_monthly(filename, base=None):
    df = pd.read_csv(PROC / filename, dtype={"region_id":"string"}, encoding="utf-8-sig")
    df["time"] = pd.to_datetime(df.time, format="%Y-%m", errors="raise")
    check_keys(df, base)
    return df.sort_values(KEY).reset_index(drop=True)
