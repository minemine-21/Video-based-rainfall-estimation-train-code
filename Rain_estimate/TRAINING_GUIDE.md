# Day irCNN Stage2 自动化训练指南

## 概述
该自动化脚本支持按照验证集事件ID(1, 2, 3, 4, 6)顺序对Day_irCNN进行交叉验证训练。每次训练时，选定一个事件作为验证集，其余事件作为训练集。

## 脚本改动说明

### 1. Day_irCNN_train_stage2.py 改动
- 新增命令行参数 `--val-event-id` 用于指定验证集事件ID
- 支持自动计算训练集： 训练集 = 所有事件 - 验证集
- 动态生成文件名和模型名，格式如下：
  - CSV: `stage2_Val({val_event_id})_WRR23_day.csv`
  - 模型: `stage2_Val({val_event_id})_WRR23_day_epoch{epoch}_MAPE{MAPE:.2f}_MAE{MAE:.2f}.pth`

### 2. run_all_training.py（新建）
- 自动化脚本，按顺序 1→2→3→4→6 依次调用训练
- 显示每个训练的进度、成功/失败状态
- 生成详细的训练总结报告

## 使用方法

### 方式 1：运行完整自动化训练（推荐）
在 Rain_estimate 目录下运行：
```bash
python run_all_training.py
```

脚本将自动按顺序训练5个模型，每个验证集一个。

### 方式 2：单独训练指定验证集
如果只想训练特定验证集(如Event 3)：
```bash
python Day_irCNN_train_stage2.py --val-event-id 3
```

参数说明：
- `--val-event-id`: 指定验证集事件ID (必须是 1, 2, 3, 4, 6 之一)

## 训练结果位置
所有训练结果保存在 `Rain_estimate/train_logs1/` 目录下：

### CSV 文件
- `stage2_Val(1)_WRR23_day.csv` — Event 1 作为验证集的训练指标
- `stage2_Val(2)_WRR23_day.csv` — Event 2 作为验证集的训练指标
- 以此类推...

### 模型和预测文件
- `stage2_Val(1)_WRR23_day_epoch*_MAPE*.pth` — 最佳模型权重
- `stage2_Val(1)_WRR23_day_epoch*_MAPE*_val_preds.csv` — 验证集预测
- `stage2_Val(1)_WRR23_day_epoch*_MAPE*_train_preds.csv` — 训练集预测

## 配置调整

如需修改训练参数，编辑 Day_irCNN_train_stage2.py 中的以下部分：

```python
# 数据路径
rgb_data_path = r'Train_data\0-Processed_data\WRR23_day_frame_改.pt'
rain_data_path = r'Train_data\0-Processed_data\WRR23_day_mask_改.pt'

# 窗口和帧设置
stack_window = 15
SELECTED_FRAME_INDICES = [4, 5, 7, 9, 11]

# 优化器和器策略
strategy = 'fine_tune_last_block'  # 'train_all' or 'fine_tune_last_block'

# 训练轮数
num_epochs = 20
```

## 常见问题

### Q: 脚本运行时找不到 Day_irCNN_stage2 模块？
A: 确保 Day_irCNN_stage2.py 与 Day_irCNN_train_stage2.py 在同一目录。

### Q: 可以从中间的事件开始训练吗？
A: 可以。修改 run_all_training.py 中的：
```python
ALL_EVENT_IDS = [3, 4, 6]  # 只训练 Event 3, 4, 6
```

### Q: 训练中断了，如何重新开始？
A: 
- 从某个事件重新开始：`python Day_irCNN_train_stage2.py --val-event-id 3`
- 重新运行自动化脚本将覆盖之前的结果

## 性能监控

自动化脚本会输出类似以下信息：
```
================================================================================
Day irCNN Stage2 自动化训练启动
开始时间: 2026-03-28 15:30:00
要处理的验证集事件: [1, 2, 3, 4, 6]
================================================================================

[1/5] 处理 Val(Event 1)
...训练输出...
✓ Val(Event 1) 训练完成
当前进度: 1/5 (20%)

[2/5] 处理 Val(Event 2)
...
```

训练完成后会生成如下总结：
```
================================================================================
训练完成总结
================================================================================
...
汇总:
  总数: 5
  成功: 5
  失败: 0

所有训练均已完成！
结果保存在: Rain_estimate/train_logs1/
```
