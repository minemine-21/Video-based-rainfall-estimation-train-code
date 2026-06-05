import pandas as pd

# 1. 读取Excel
input_file = r'Train_data\3-Rain_gauge\WRR23雨量计_插值秒.xlsx'   # 替换为你的文件路径
df = pd.read_excel(input_file)

# 2. 时间列转为datetime
df['Datetime'] = pd.to_datetime(df['Datetime'])

# 3. 按事件分组处理
result_list = []

for event, group in df.groupby('Event'):
    # 按时间排序（非常重要）
    group = group.sort_values('Datetime').set_index('Datetime')
    
    # 4. 15秒窗口（左闭右闭）
    resampled = group['Intensity'].resample('15S').mean()
    
    # 5. 构造结果DataFrame
    temp_df = resampled.reset_index()
    temp_df['Time'] = temp_df['Datetime']
   
    
    # 6. 添加事件列
    temp_df['Event'] = event
    
    # 7. 重命名
    temp_df = temp_df.rename(columns={'Intensity': 'Mean_Intensity'})
    
    # 8. 调整列顺序
    temp_df = temp_df[['Event', 'Time', 'Mean_Intensity']]
    
    result_list.append(temp_df)

# 9. 合并所有事件
final_df = pd.concat(result_list, ignore_index=True)

# 10. 将时间戳格式化到秒级别（确保CSV中包含秒）
final_df['Time'] = final_df['Time'].dt.strftime('%Y-%m-%d %H:%M:%S')

# 11. 输出CSV
output_file = r'Train_data\3-Rain_gauge\WRR23雨量计_插值15秒.csv'
final_df.to_csv(output_file, index=False)

print("处理完成，已输出到:", output_file)