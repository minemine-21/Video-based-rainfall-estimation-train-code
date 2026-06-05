import pandas as pd

# 读取有问题的 Excel，并输出规范三列
input_path = r"Train_data\3-Rain_gauge_new\JOH_雨量计.xlsx"
out_path = r"Train_data\3-Rain_gauge\JOH雨量计_清洗后.xlsx"

# 只读需要的列：Events、Date、Time、Intensity (索引 0, 1, 2, 5)
df = pd.read_excel(input_path, usecols=[0, 1, 2, 5])
# 为读取的列分配正确的名称
df.columns = ["Event", "Date", "T", "Intensity"]

# 填充事件编号
df["Event"] = df["Event"].ffill()

# 合并日期和时间
# 确保 'Date' 列是 datetime 对象，以便安全地提取日期部分
df['Date'] = pd.to_datetime(df['Date'])
# 将日期部分转为 'YYYY-MM-DD' 格式字符串，并与 'T' 列合并
# 确保 'T' 列是字符串格式以避免潜在的类型问题
df["Datetime"] = df['Date'].dt.strftime('%Y-%m-%d') + ' ' + df['T'].astype(str)
# 转换为 datetime 对象
df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")

# 删除时间转换失败行与关键字段缺失行
df = df.dropna(subset=["Event", "Datetime", "Intensity"]).copy()

# 仅保留并重命名为目标三列
result_df = df[["Event", "Datetime", "Intensity"]].rename(
    columns={"Event": "eventid", "Datetime": "time", "Intensity": "intensity"}
)

# 可选：按事件和时间排序，保证输出稳定
result_df = result_df.sort_values(["eventid", "time"]).reset_index(drop=True)

# 保存为新的 Excel
result_df.to_excel(out_path, index=False)
print(f"读取与清洗完成，结果已保存到: {out_path}")