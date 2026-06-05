import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from Night_irCNN_stage1 import irCNN  
import os
import numpy as np
import datetime
import csv
from torchvision import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
import re
import random
import os
import torch.backends.cudnn as cudnn
import pandas as pd

def calculate_metrics(y_true, y_pred):
    # 确保输入是展平的 numpy 数组，并脱离计算图
    y_true = y_true.detach().cpu().numpy().flatten()
    y_pred = y_pred.detach().cpu().numpy().flatten()
    
    # 为避免除以零，在分母上添加一个很小的数 epsilon
    epsilon = 1e-8

    # 1. MAE (Mean Absolute Error) 平均绝对误差
    mae = np.mean(np.abs(y_true - y_pred))

    # 2. MAPE (Mean Absolute Percentage Error) 平均绝对百分比误差
    #mape = np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100
     # 只对y_true不为0的样本计算
    nonzero_mask = np.abs(y_true) >= 6
    if np.any(nonzero_mask):
        mape = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100
    else:
        mape = np.nan  # 如果全为0，返回nan

    # 3. R² (Coefficient of Determination) 决定系数
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + epsilon))

    # 4. NSE (Nash-Sutcliffe model Efficiency) 纳什效率系数
    numerator_nse = np.sum((y_true - y_pred) ** 2)
    denominator_nse = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = 1 - (numerator_nse / (denominator_nse + epsilon))

    # 5. KGE (Kling-Gupta Efficiency) 克林-古普塔效率
    # 计算皮尔逊相关系数 r
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    
    # 检查标准差是否为零
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    if std_true == 0 or std_pred == 0:
        r = 0 # 如果任一标准差为零，则无法计算相关性
    else:
        r = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 1.0

    # 计算标准差比 alpha
    alpha = std_pred / (std_true + epsilon)
    # 计算均值比 beta
    beta = mean_pred / (mean_true + epsilon)
    # 计算 KGE
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

    # 新增: SMAPE (Symmetric Mean Absolute Percentage Error)
    numerator_smape = np.abs(y_true - y_pred)
    denominator_smape = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = np.mean(numerator_smape / (denominator_smape + epsilon)) * 100

    return {"MAE": mae, "MAPE": mape, "SMAPE": smape, "R2": r2, "NSE": nse, "KGE": kge}

class RainfallDataset(Dataset):
    def __init__(self, pt_file_path, event_ids_to_use=None, transform=None, time_range=None, within_range=True):
        print(f"正在从 {pt_file_path} 加载数据...")
        data = torch.load(pt_file_path, weights_only=False)
        
        images = data['images']
        labels = data['labels']
        # 假设 .pt 文件中包含一个名为 'event' 的键
        events = data['event']
        times = data.get('time', None)

        self.transform = transform

        if event_ids_to_use:
            event_set = set(event_ids_to_use)
            print(f"正在筛选 event 编号为 {sorted(list(event_set))} 的数据...")

            indices = []
            for i, event_val in enumerate(events):
                try:
                    # 确保 event_val 是字符串
                    s_event = str(event_val) 
                    # 使用正则表达式查找数字
                    match = re.search(r'\d+', s_event)
                    if match:
                        # 如果找到数字，将其转换为 int 并进行比较
                        numeric_event = int(match.group(0))
                        if numeric_event in event_set:
                            indices.append(i)

                except (ValueError, TypeError):
                    # 如果转换失败（比如 event_val 是空的或格式不对），就跳过
                    continue
            
            if not indices:
                    print(f"警告: 在数据文件中未找到任何指定的 event 编号 {event_ids_to_use}。数据集将为空。")

            self.images = images[indices]
            self.labels = labels[indices]
        else:
            print("未指定 event 编号，加载全部数据...")
            self.images = images
            self.labels = labels

        # 按时间范围过滤（time_range 为 (start_time, end_time) 元组）
        if time_range is not None and times is not None:
            start_time, end_time = time_range
            print(f"按时间范围过滤（within_range={within_range}）: {start_time} 到 {end_time}")
            try:
                time_array = np.array(times)
                if within_range:
                    # 选择时间在范围内的样本（验证集）
                    mask = (time_array >= start_time) & (time_array <= end_time)
                else:
                    # 选择时间在范围外的样本（训练集）
                    mask = (time_array < start_time) | (time_array > end_time)
                time_indices = np.where(mask)[0]
                if len(time_indices) > 0:
                    self.images = self.images[time_indices]
                    self.labels = self.labels[time_indices]
                    print(f"时间范围过滤后，样本数: {len(self.labels)}")
                else:
                    print(f"警告: 时间范围内未找到任何样本。数据集将为空。")
            except Exception as e:
                print(f"时间范围过滤出错: {e}，将继续使用全部数据。")
        elif time_range is not None and times is None:
            print("警告: 指定了时间范围但数据文件中没有时间信息，将忽略时间过滤。")

        print(f"数据加载并筛选完毕。样本总数: {len(self.labels)}")

    def __len__(self):
        """返回数据集中的样本总数。"""
        return len(self.labels)

    def __getitem__(self, idx):
        """
        根据索引 idx 获取一个样本。
        这是实现动态数据增强的核心所在。
        """
        image = self.images[idx]
        label = self.labels[idx]

        # 如果定义了 transform，则应用它
        if self.transform:
            image = self.transform(image)
        
        return image, label

def train_and_validate_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=25, csv_path=None, best_model_dir=None):
    # 检查是否有可用的GPU，并移动模型到相应设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 用于记录每个epoch的指标
    history = {'train_loss': [], 'val_loss': [], 'val_metrics': []}
    
    # 用于保存最佳模型，基于KGE指标
    import datetime
    best_mape = 30
    best_val_loss = float('inf')
    best_model_path = None

    print(f"开始在 {device} 上训练...")

    for epoch in range(num_epochs):
        # --- 训练阶段 ---
        model.train()  # 设置模型为训练模式
        running_loss = 0.0
        running_train_loss = 0.0
        all_train_labels = []
        all_train_preds = []
        for inputs, labels in train_loader:
            # 将数据移动到指定设备
            inputs, labels = inputs.to(device), labels.to(device)

            # 梯度清零
            optimizer.zero_grad()

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, labels.view(-1, 1))  # 确保标签形状为 (batch_size, 1)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_train_loss += loss.item() * inputs.size(0)
            all_train_labels.append(labels.view(-1, 1))
            all_train_preds.append(outputs)

        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)

        # 训练集指标
        all_train_labels_tensor = torch.cat(all_train_labels)
        all_train_preds_tensor = torch.cat(all_train_preds)
        train_metrics = calculate_metrics(all_train_labels_tensor, all_train_preds_tensor)
        train_metrics['loss'] = epoch_loss

        # --- 验证阶段 ---
        model.eval()  # 设置模型为评估模式
        all_labels = []
        all_preds = []
        with torch.no_grad():  # 在此模式下，不计算梯度，节省计算资源
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                
                all_labels.append(labels.view(-1, 1))
                all_preds.append(outputs)
        
        # 将所有批次的标签和预测拼接成一个Tensor
        all_labels_tensor = torch.cat(all_labels)
        all_preds_tensor = torch.cat(all_preds)

        # 在验证集上计算评估指标
        metrics = calculate_metrics(all_labels_tensor, all_preds_tensor)
        metrics['loss'] = criterion(all_preds_tensor, all_labels_tensor).item()
        history['val_metrics'].append(metrics)

        print(f"--- Epoch {epoch+1}/{num_epochs} ---")
        print(f"训练损失 (Train Loss): {epoch_loss:.4f}")
        print(f"验证指标 (Validation Metrics):")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # 检查是否是当前最佳模型并保存
        # 保存最优模型，命名包含时间和验证集loss
        if metrics['MAPE'] < best_mape:
            best_mape = metrics['MAPE']
            best_val_loss = metrics['loss']
            nowstr = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            if best_model_dir is None:
                best_model_dir = '.'
            os.makedirs(best_model_dir, exist_ok=True)
            best_model_path = os.path.join(best_model_dir, f"stage1_All_1_WRR23_Epoch_{epoch}_MAPE{best_mape:.2f}_valLoss{best_val_loss:.2f}.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"发现新最佳模型，已保存: {best_model_path} (MAPE: {best_mape:.4f}, val_loss: {best_val_loss:.4f})")

        # 保存每个epoch的训练和验证指标
        if 'all_metrics' not in history:
            history['all_metrics'] = []
        row = {'epoch': epoch+1}
        for k, v in train_metrics.items():
            row[f'train_{k}'] = v
        for k, v in metrics.items():
            row[f'val_{k}'] = v
        history['all_metrics'].append(row)

    print("\n训练完成。")
    # 保存到csv
    if csv_path is not None and 'all_metrics' in history:
        keys = history['all_metrics'][0].keys()
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history['all_metrics'])
        print(f"训练过程指标已保存到 {csv_path}")
    return history


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across numpy, random, torch and cudnn."""
    seed = int(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Make cudnn deterministic (may slow down)
    cudnn.deterministic = True
    cudnn.benchmark = False


def worker_init_fn(worker_id):
    # Each dataloader worker should have a different, but reproducible seed
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# 主执行模块
if __name__ == '__main__':
    # --- 1. 数据准备 ---
    data_path = r'Train_data\0-Processed_data\WRR23_night.pt'
    preTrained_model_path = None
    # 你可以在这里自定义保存路径
    out_dir = r'Rain_estimate\train_logs'  # 结果保存目录
    os.makedirs(out_dir, exist_ok=True)
    nowstr = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    csv_path = os.path.join(out_dir, f'train_stage1_All_1_WRR23.csv')
    best_model_dir = out_dir
    #strategy = 'fine_tune_last_block' 
    strategy = 'train_all'
    
    SPLIT_STRATEGY = 'random_split'  # 'by_event_id' 或 'random_split' 或 'time_range_split'
    # =========================================================================

    if not os.path.exists(data_path):
        print(f"错误: 未找到预处理数据 '{data_path}'。")
    else:
        # ----- 设置随机种子以保证可复现 -----
        SEED = 42
        set_seed(SEED)
        print(f"随机种子已设置为 {SEED}。")
        # --- 2. 定义数据增强和预处理流程 ---
        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]
        train_transform = transforms.Compose([
            #transforms.RandomRotation(degrees=30),
            #transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
        ])
        
        val_transform = transforms.Compose([
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
        ])

        # --- 3. 根据所选策略加载和划分数据 ---
        if SPLIT_STRATEGY == 'random_split':
            print("--- 使用策略: 从 Event 池随机划分 ---")
            # 定义要加载的所有 event
            events_for_this_run = [7,8,9,10,11,12]
                   
            # 步骤 3.1: 加载包含所有指定 event 的完整数据集
            # 注意：这里不传入 transform，因为增强操作要在划分后应用
            full_dataset_obj = RainfallDataset(pt_file_path=data_path, event_ids_to_use=events_for_this_run)
            
            # 步骤 3.2: 随机划分数据集为训练集和验证集
            train_size = int(0.75 * len(full_dataset_obj))
            val_size = len(full_dataset_obj) - train_size
            generator = torch.Generator().manual_seed(SEED)
            train_subset, val_subset = random_split(full_dataset_obj, [train_size, val_size], generator=generator)

            # 步骤 3.3: 定义辅助类，为 Subset 应用各自的 transform
            class TransformedSubset(Dataset):
                def __init__(self, subset, transform=None):
                    self.subset = subset
                    self.transform = transform
                def __getitem__(self, index):
                    x, y = self.subset[index]
                    if self.transform:
                        x = self.transform(x)
                    return x, y
                def __len__(self):
                    return len(self.subset)

            # 步骤 3.4: 为训练集和验证集应用各自的转换流程
            train_dataset = TransformedSubset(train_subset, transform=train_transform)
            val_dataset = TransformedSubset(val_subset, transform=val_transform)

        elif SPLIT_STRATEGY == 'by_event_id':
            print("--- 使用策略: 按 Event ID 划分 ---")
            # 在这里分别定义用于训练和验证的 event 编号列表
            train_event_ids = [7, 9, 10, 11, 12]
            val_event_ids = [8]

            print("--- 正在创建训练数据集 ---")
            train_dataset = RainfallDataset(
                pt_file_path=data_path,
                event_ids_to_use=train_event_ids,
                transform=train_transform
            )
            print("\n--- 正在创建验证数据集 ---")
            val_dataset = RainfallDataset(
                pt_file_path=data_path,
                event_ids_to_use=val_event_ids,
                transform=val_transform
            )

        elif SPLIT_STRATEGY == 'time_range_split':
            print("--- 使用策略: 按时间范围划分 ---")
            # 定义时间范围（验证集）：时间在此范围内的样本为验证集，范围外的为训练集
            # 时间格式需要与 .pt 文件中 'time' 字段的格式一致（通常为数字或 datetime）
            time_range_start = pd.Timestamp('2020-06-26 17:26:45')
            time_range_end = pd.Timestamp('2020-06-26 17:40:45')
            
            if time_range_start is None or time_range_end is None:
                raise ValueError("请设置 time_range_start 和 time_range_end 来使用 'time_range_split' 策略。")
            
            print("--- 正在创建训练数据集（时间范围外）---")
            train_dataset = RainfallDataset(
                pt_file_path=data_path,
                event_ids_to_use=None,
                transform=train_transform,
                time_range=(time_range_start, time_range_end),
                within_range=False  # 训练集：时间在范围外
            )
            
            print("\n--- 正在创建验证数据集（时间范围内）---")
            val_dataset = RainfallDataset(
                pt_file_path=data_path,
                event_ids_to_use=None,
                transform=val_transform,
                time_range=(time_range_start, time_range_end),
                within_range=True  # 验证集：时间在范围内
            )

        else:
            raise ValueError("无效的 SPLIT_STRATEGY. 请选择 'by_event_id' 或 'random_split' 或 'time_range_split'.")

        # --- 4. 检查数据集并创建 DataLoader ---
        if 'train_dataset' not in locals() or 'val_dataset' not in locals() or len(train_dataset) == 0 or len(val_dataset) == 0:
            print("错误：训练集或验证集为空，请检查 event_ids 是否正确。程序将终止。")
            exit()
            
        print(f"\n数据集准备完毕: {len(train_dataset)} 个训练样本, {len(val_dataset)} 个验证样本。")
        # 使用 generator 和 worker_init_fn 保证 DataLoader 的可复现性
        g = torch.Generator()
        g.manual_seed(SEED)
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn, generator=g)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn)

        # --- 5. 模型、损失函数、优化器初始化 ---
        print("\n正在初始化模型...")
        model = irCNN(fine_tune_strategy=strategy, weights_path=preTrained_model_path)
        criterion =nn.SmoothL1Loss()
        if strategy == 'fine_tune_last_block':
            params_to_update = [
                {'params': model.resnet.fc.parameters(), 'lr': 1e-3},
                {'params': model.resnet.layer4.parameters(), 'lr': 1e-4}
            ]
            optimizer = optim.Adam(params_to_update, lr=1e-3)
            print("优化器已配置差分学习率 (回归头: 1e-3, layer4: 1e-4)。")
        else:
            params_to_update = [
                {'params': model.resnet.fc.parameters(), 'lr': 1e-4},
            ]
            optimizer = optim.Adam(model.parameters(), lr=1e-4)
            print("优化器已为所有可训练参数配置统一学习率 (0.0001)。")
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)

        # --- 6. 开始训练和验证 ---
        NUM_EPOCHS = 50
        history = train_and_validate_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=NUM_EPOCHS, csv_path=csv_path, best_model_dir=best_model_dir)
        
        print("\n所有周期的验证指标历史记录:")
        for i, metrics in enumerate(history['val_metrics']):
            mape_val = metrics.get('MAPE', float('nan'))
            print(f"Epoch {i+1}: MAE={metrics['MAE']:.4f}, MAPE={mape_val:.2f}%, R2={metrics['R2']:.4f}, NSE={metrics['NSE']:.4f}, KGE={metrics['KGE']:.4f}")