# 多源练习数据与替换说明

所有文件均为合成数据。先在副本中换数据，保留单独一份原始文件。每行的空间尺度和时间单位须先确定，课程按月末可见的信息预测。CSV 采用 UTF-8，日期写作 `YYYY-MM-DD`，月报写作 `YYYY-MM`，编码作为文本保存。

| 文件 | 每行代表什么 | 需要核对的字段 |
|---|---|---|
| region_mapping.csv | 一个地区 | `region_id` 唯一，`name_zh`、`name_en`、`short_name` 为别名，禁止同一别名匹配多个地区 |
| cases.csv | 地区、日期、病种 | `area,date,disease,count`，当日新增报告数，零例显式记录 |
| stations.csv | 一个气象站 | `station_id,area`，示例假设研究期间归属固定 |
| weather.csv | 站点、日期 | `station_id,date,tmean_c,tmax_c,rain_mm`，温度为 °C，降水为当日累计 mm。上海一站故意缺 2016 年 2 月 29 日 |
| air.nc | 月份和一个格点 | NetCDF3，PM2.5 单位 µg/m³。按 D03 检查变量、时间与坐标。已有 NetCDF4 文件时需按实际格式调整读取步骤 |
| grid_weights.csv | 地区和格点 | `region_id,lat,lon,weight`，各地权重和为 1。练习权重仅作示意，换数据时按自己的边界和网格重新确定 |
| geography.csv | 地区 | `region_id,area_km2`，面积单位为平方公里 |
| population.csv | 地区与统计年度 | `area,year,published_on,population`，人数与实际发布日 |
| economy.xlsx 和 economy.csv | 同一年度经济表的两种格式 | 工作表“年度经济”，对应 `region_id,year,published_on,gdp_100m`，GDP 单位为亿元。D04 使用 CSV |
| migration.csv | 有方向的两地流动和月份 | `origin_id,destination_id,month,people`，当月人数。本例只计研究区内部不同地区之间的流动 |

人口与经济数据包含研究期开始前已发布的历史资料。若首月尚无可用记录，补充早期历史或重新确定共同起点。缺少一个来源时请勿沿用该来源的模拟数据。

完成后保留 `data/processed/` 中的核查表，模型输入见 `data/standard/my_dataset/dataset_card.json`。更换数据时还应记录病种、报告口径、来源和授权、区划版本、发布时间、更新频率及处理方法。
