import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import os
import numpy as np
import datetime
import csv
from torchvision import transforms
from torch.optim.lr_scheduler import ReduceLROnPlateau
import re
import random
import torch.backends.cudnn as cudnn
import pandas as pd
from Day_irCNN_stage1 import OptimizedDualNet

# ==========================================
# 1. 评估指标函数 (保持不变)
# ==========================================
def calculate_metrics(y_true, y_pred):
    y_true = y_true.detach().cpu().numpy().flatten()
    y_pred = y_pred.detach().cpu().numpy().flatten()
    epsilon = 1e-8

    mae = np.mean(np.abs(y_true - y_pred))

    nonzero_mask = np.abs(y_true) >= 6
    if np.any(nonzero_mask):
        mape = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100
    else:
        mape = np.nan

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + epsilon))

    numerator_nse = np.sum((y_true - y_pred) ** 2)
    denominator_nse = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = 1 - (numerator_nse / (denominator_nse + epsilon))

    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    if std_true == 0 or std_pred == 0:
        r = 0
    else:
        r = np.corrcoef(y_true, y_pred)[0, 1] if len(y_true) > 1 else 1.0

    alpha = std_pred / (std_true + epsilon)
    beta = mean_pred / (mean_true + epsilon)
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

    numerator_smape = np.abs(y_true - y_pred)
    denominator_smape = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = np.mean(numerator_smape / (denominator_smape + epsilon)) * 100

    return {"MAE": mae, "MAPE": mape, "SMAPE": smape, "R2": r2, "NSE": nse, "KGE": kge}

# ==========================================
# 2. 双通道数据集定义
# ==========================================
class DualRainfallDataset(Dataset):
    def __init__(self, rgb_pt_file_path, rain_pt_file_path, event_ids_to_use=None, 
                 rgb_transform=None, rain_transform=None, time_range=None, within_range=True):
        print(f"正在从 {rgb_pt_file_path} 和 {rain_pt_file_path} 加载双通道数据...")
        
        # 加载两个数据文件
        rgb_data = torch.load(rgb_pt_file_path, weights_only=False)
        rain_data = torch.load(rain_pt_file_path, weights_only=False)
        
        # 确保两个文件长度一致
        assert len(rgb_data['images']) == len(rain_data['images']), "RGB和雨痕数据样本数不匹配！"

        images_rgb = rgb_data['images']
        images_rain = rain_data['images']
        labels = rgb_data['labels'] # 标签以RGB文件为准
        events = rgb_data['event']
        times = rgb_data.get('time', None)

        self.rgb_transform = rgb_transform
        self.rain_transform = rain_transform

        # --- 筛选逻辑 (使用同一个 mask 筛选 RGB 和 Rain) ---
        mask = np.ones(len(labels), dtype=bool)

        if event_ids_to_use:
            event_set = set(event_ids_to_use)
            print(f"正在筛选 event 编号为 {sorted(list(event_set))} 的数据...")
            for i, event_val in enumerate(events):
                try:
                    match = re.search(r'\d+', str(event_val))
                    if match and int(match.group(0)) not in event_set:
                        mask[i] = False
                    elif not match:
                        mask[i] = False
                except:
                    mask[i] = False

        if time_range is not None and times is not None:
            start_time, end_time = time_range
            print(f"按时间范围过滤: {start_time} 到 {end_time}")
            time_array = np.array(times)
            if within_range:
                time_mask = (time_array >= start_time) & (time_array <= end_time)
            else:
                time_mask = (time_array < start_time) | (time_array > end_time)
            mask = mask & time_mask

        indices = np.where(mask)[0]
        self.images_rgb = images_rgb[indices]
        self.images_rain = images_rain[indices]
        self.labels = labels[indices]

        print(f"数据加载并筛选完毕。样本总数: {len(self.labels)}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        rgb_img = self.images_rgb[idx]
        rain_img = self.images_rain[idx]
        label = self.labels[idx]

        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)
        if self.rain_transform:
            rain_img = self.rain_transform(rain_img)
        
        # 返回元组 ((rgb, rain), label)
        return (rgb_img, rain_img), label

# ==========================================
# 3. 辅助类：支持双通道的 Subset
# ==========================================
class DualTransformedSubset(Dataset):
    def __init__(self, subset, rgb_transform=None, rain_transform=None):
        self.subset = subset
        self.rgb_transform = rgb_transform
        self.rain_transform = rain_transform

    def __getitem__(self, index):
        (rgb_img, rain_img), y = self.subset[index]
        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)
        if self.rain_transform:
            rain_img = self.rain_transform(rain_img)
        return (rgb_img, rain_img), y

    def __len__(self):
        return len(self.subset)

# ==========================================
# 4. 双流模型定义 (从 irCNN_stage1 导入)
# ==========================================

# ==========================================
# 5. 训练和验证主循环 (适配双输入)
# ==========================================
def train_and_validate_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=25, seed=42, csv_path=None, best_model_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    history = {'train_loss': [], 'val_loss': [], 'val_metrics': []}
    best_mape = 21
    best_val_loss = float('inf')

    print(f"开始在 {device} 上训练...")

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        all_train_labels = []
        all_train_preds = []
        
        # 修改点：解包 DataLoader 返回的 ((rgb, rain), label)
        for (rgb_inputs, rain_inputs), labels in train_loader:
            rgb_inputs, rain_inputs, labels = rgb_inputs.to(device), rain_inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            # 修改点：双通道输入
            outputs = model(rgb_inputs, rain_inputs)
            loss = criterion(outputs, labels.view(-1, 1))

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * rgb_inputs.size(0)
            all_train_labels.append(labels.view(-1, 1))
            all_train_preds.append(outputs)

        epoch_loss = running_loss / len(train_loader.dataset)
        all_train_labels_tensor = torch.cat(all_train_labels)
        all_train_preds_tensor = torch.cat(all_train_preds)
        train_metrics = calculate_metrics(all_train_labels_tensor, all_train_preds_tensor)
        train_metrics['loss'] = epoch_loss

        model.eval()
        all_labels = []
        all_preds = []
        with torch.no_grad():
            # 修改点：双通道输入验证
            for (rgb_inputs, rain_inputs), labels in val_loader:
                rgb_inputs, rain_inputs, labels = rgb_inputs.to(device), rain_inputs.to(device), labels.to(device)
                outputs = model(rgb_inputs, rain_inputs)
                all_labels.append(labels.view(-1, 1))
                all_preds.append(outputs)
        
        all_labels_tensor = torch.cat(all_labels)
        all_preds_tensor = torch.cat(all_preds)

        metrics = calculate_metrics(all_labels_tensor, all_preds_tensor)
        metrics['loss'] = criterion(all_preds_tensor, all_labels_tensor).item()
        history['val_metrics'].append(metrics)

        print(f"--- Epoch {epoch+1}/{num_epochs} ---")
        print(f"训练损失: {epoch_loss:.4f} | 验证损失: {metrics['loss']:.4f} | MAPE: {metrics['MAPE']:.4f} | KGE: {metrics['KGE']:.4f}")
        
        if metrics['MAPE'] < best_mape:
            best_mape = metrics['MAPE']
            best_val_loss = metrics['loss']
            nowstr = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            os.makedirs(best_model_dir, exist_ok=True)
            best_model_path = os.path.join(best_model_dir, f"stage1_Val(1)_WRR23_day_Epoch_{epoch}_MAE{metrics['MAE']:.2f}_MAPE{best_mape:.2f}.pth")
            torch.save(model.state_dict(), best_model_path)

        if 'all_metrics' not in history:
            history['all_metrics'] = []
        row = {'epoch': epoch+1}
        for k, v in train_metrics.items(): row[f'train_{k}'] = v
        for k, v in metrics.items(): row[f'val_{k}'] = v
        history['all_metrics'].append(row)

    if csv_path:
        keys = history['all_metrics'][0].keys()
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history['all_metrics'])
    return history

def set_seed(seed: int = 42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# ==========================================
# 6. 主程序
# ==========================================
if __name__ == '__main__':
    # --- 1. 数据路径定义 -------------------------------------------------------------
    rgb_data_path = r'Train_data\0-Processed_data\WRR23_day_frame.pt'            # 原始 RGB 图片
    rain_data_path = r'Train_data\0-Processed_data\WRR23_day_mask.pt'      # 雨痕二值图片 (同大小，同字段)
    
    out_dir = r'Rain_estimate\train_logs'
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f'stage1_Val(1)_WRR23_day.csv')
    SPLIT_STRATEGY = 'by_event_id' # 'by_event_id' 或 'random_split' 或 'time_range_split'

    SEED = 42
    set_seed(SEED)

    # --- 2. 变换设置 ----------------------------------------------------------------
    # RGB 图片需要 ImageNet 标准归一化
    rgb_transform = transforms.Compose([
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # 雨痕二值图像只需转换为 3 通道并归一化到 [0,1]
    def _ensure_3ch(x: torch.Tensor):
        # 支持 (H, W) 或 (1, H, W) 掩膜，统一到 (3, H, W)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        return x

    def _scale_to_unit(x: torch.Tensor):
        # 将整数/0-255或错误缩放的浮点统一到[0,1]
        if x.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
            x = x.float().div(255.0)
        else:
            m = float(x.max().item()) if x.numel() > 0 else 1.0
            if m > 1.0:
                x = x / 255.0
        return x

    rain_transform = transforms.Compose([
        transforms.Lambda(_ensure_3ch),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Lambda(_scale_to_unit),
    ])

    # --- 3. 数据划分逻辑 -------------------------------------------------------------
    if SPLIT_STRATEGY == 'random_split':
        print("--- 使用策略: 从 Event 池随机划分 ---")
        events_for_this_run = [1,2,3,4,6]
        full_dataset_obj = DualRainfallDataset(rgb_data_path, rain_data_path, event_ids_to_use=events_for_this_run)
        
        train_size = int(0.75 * len(full_dataset_obj))
        val_size = len(full_dataset_obj) - train_size
        generator = torch.Generator().manual_seed(SEED)
        train_subset, val_subset = random_split(full_dataset_obj, [train_size, val_size], generator=generator)

        train_dataset = DualTransformedSubset(train_subset, rgb_transform=rgb_transform, rain_transform=rain_transform)
        val_dataset = DualTransformedSubset(val_subset, rgb_transform=rgb_transform, rain_transform=rain_transform)

    elif SPLIT_STRATEGY == 'by_event_id':
        print("--- 使用策略: 按 Event ID 划分 ---")
        # 根据需要设置训练/验证的事件编号
        train_event_ids = [6, 2, 4, 3]
        val_event_ids = [1]

        print("--- 正在创建训练数据集 ---")
        train_dataset = DualRainfallDataset(
            rgb_pt_file_path=rgb_data_path,
            rain_pt_file_path=rain_data_path,
            event_ids_to_use=train_event_ids,
            rgb_transform=rgb_transform,
            rain_transform=rain_transform
        )

        print("\n--- 正在创建验证数据集 ---")
        val_dataset = DualRainfallDataset(
            rgb_pt_file_path=rgb_data_path,
            rain_pt_file_path=rain_data_path,
            event_ids_to_use=val_event_ids,
            rgb_transform=rgb_transform,
            rain_transform=rain_transform
        )

    elif SPLIT_STRATEGY == 'time_range_split':
        print("--- 使用策略: 按时间范围划分 ---")
        # 将下述时间替换为你数据中存在的时间戳（与 .pt 的 'time' 字段一致，通常为 pandas.Timestamp）
        time_range_start = pd.Timestamp('2020-06-26 17:26:45')
        time_range_end = pd.Timestamp('2020-06-26 17:40:45')

        if time_range_start is None or time_range_end is None:
            raise ValueError("未设置时间范围，无法使用 time_range_split。请设置 time_range_start 和 time_range_end。")

        print("--- 正在创建训练数据集（时间范围外）---")
        train_dataset = DualRainfallDataset(
            rgb_pt_file_path=rgb_data_path,
            rain_pt_file_path=rain_data_path,
            event_ids_to_use=None,
            rgb_transform=rgb_transform,
            rain_transform=rain_transform,
            time_range=(time_range_start, time_range_end),
            within_range=False
        )

        print("\n--- 正在创建验证数据集（时间范围内）---")
        val_dataset = DualRainfallDataset(
            rgb_pt_file_path=rgb_data_path,
            rain_pt_file_path=rain_data_path,
            event_ids_to_use=None,
            rgb_transform=rgb_transform,
            rain_transform=rain_transform,
            time_range=(time_range_start, time_range_end),
            within_range=True
        )

    # （注：'by_event_id' 和 'time_range_split' 逻辑类似，直接换用 DualRainfallDataset 即可）

    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, pin_memory=True, worker_init_fn=worker_init_fn, generator=g)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, pin_memory=True, worker_init_fn=worker_init_fn)

    # --- 4. 初始化双流模型与优化器 ---
    model = OptimizedDualNet(rain_dim=512, dropout_rate=0.5)
    criterion = nn.SmoothL1Loss()

    # --- 5. 差分学习率策略 (关键点) ---
    # RGB预训练部分 LR 较小，雨痕(随机初始化)和回归头 LR 较大
    params_to_update = [
        {'params': model.rgb_encoder.parameters(), 'lr': 1e-4}, # 预训练部分，防止破坏权重
        {'params': model.rain_encoder.parameters(), 'lr': 1e-4},
        # {'params': model.fusion_layer.parameters(), 'lr': 5e-4}, 
        {'params': model.regressor.parameters(), 'lr': 1e-4}     # 全连接层
    ]
    optimizer = optim.Adam(params_to_update, weight_decay=1e-4)
    print("已应用差分学习率：RGB(1e-4), Rain(1e-4), Fusion(5e-4), Regressor(1e-4).")

    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)

    # --- 6. 训练 ---
    history = train_and_validate_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=50, seed=SEED, csv_path=csv_path, best_model_dir=out_dir)