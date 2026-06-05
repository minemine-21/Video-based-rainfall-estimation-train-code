import pandas as pd
import numpy as np

def interpolate_rainfall_to_second(input_file, output_file, time_column='time', value_column='intensity'):
    """
    将降雨强度数据线性插值到秒级，并按事件分组输出。

    参数：
        input_file (str): 输入 Excel 文件路径
        output_file (str): 输出 Excel 文件路径
        time_column (str): 用作时间基准的列名，默认为 'time'
        value_column (str): 需要插值的强度列名，默认为 'intensity'
    """
    # 读取 Excel，将时间列解析为 datetime
    df = pd.read_excel(input_file, parse_dates=[time_column])
    
    # 确保数据按事件分组（cameraid + eventid 组合，避免不同设备事件号重复）
    group_cols = ['cameraid', 'eventid']
    # 如果数据中不存在 cameraid 或 eventid，可根据实际调整，这里假设存在
    if not all(col in df.columns for col in group_cols):
        raise ValueError("输入数据缺少 cameraid 或 eventid 列，无法按事件分组")
    
    # 存储所有插值后的片段
    interpolated_frames = []
    
    # 按事件分组处理
    for (cam_id, event_id), group in df.groupby(group_cols):
        # 按时间排序，确保单调递增
        group = group.sort_values(time_column).drop_duplicates(subset=[time_column])
        
        # 至少需要两个点才能进行有效插值
        if len(group) < 2:
            print(f"警告: 事件 {cam_id}-{event_id} 数据点不足2个，跳过插值")
            continue
        
        # 提取时间和强度值
        time_vals = group[time_column]
        intensity_vals = group[value_column]
        
        # 生成从起始到结束的每秒时间范围
        start_time = time_vals.min()
        end_time = time_vals.max()
        second_range = pd.date_range(start=start_time, end=end_time, freq='S')
        
        # 将原始数据设为时间索引
        group_indexed = group.set_index(time_column)[[value_column]]
        
        # 重索引到每秒时间范围，然后线性插值
        group_interp = group_indexed.reindex(second_range)
        group_interp[value_column] = group_interp[value_column].interpolate(method='linear')
        
        # 检查插值后是否还有 NaN（理论上端点有值，内部全填充，但保险起见向前/向后填充）
        if group_interp[value_column].isna().any():
            group_interp[value_column] = group_interp[value_column].fillna(method='ffill').fillna(method='bfill')
        
        # 添加分组标识列
        group_interp['cameraid'] = cam_id
        group_interp['Event'] = event_id
        # 将时间索引还原为列
        group_interp.reset_index(inplace=True)
        group_interp.rename(columns={'index': 'Datetime'}, inplace=True)
        
        # 保留需要的列顺序
        group_interp = group_interp[['cameraid', 'Event', 'Datetime', value_column]]
        interpolated_frames.append(group_interp)
    
    if not interpolated_frames:
        raise ValueError("没有成功生成任何插值数据，请检查输入数据")
    
    # 合并所有事件结果
    result = pd.concat(interpolated_frames, ignore_index=True)
    
    # 按时间和事件排序输出
    result = result.sort_values(['cameraid', 'Event', 'Datetime']).reset_index(drop=True)
    
    # 输出到 Excel
    result.to_excel(output_file, index=False)
    print(f"插值完成！共生成 {len(result)} 行秒级数据，已保存至 {output_file}")
    
    return result

if __name__ == '__main__':
    # 使用示例（请根据实际文件路径修改）
    input_excel = r"Train_data\3-Rain_gauge_new\JOH雨量计_校正后.xlsx"   # 输入的 Excel 文件名
    output_excel = r"Train_data\3-Rain_gauge_new\JOH雨量计_校正插值后.xlsx"
    
   
    
    # 若需要使用 'time_corr' 列进行插值，可调用：
    interpolate_rainfall_to_second(input_excel, output_excel, time_column='time_corr')
