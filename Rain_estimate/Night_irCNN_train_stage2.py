import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torch.utils.data._utils.collate import default_collate
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
import numpy as np
import os
import re
import csv
import datetime
import math
from Night_irCNN_stage2 import irCNN
import random
import torch.backends.cudnn as cudnn
import pandas as pd

def set_seed(seed: int = 42):
    """Set random seed for reproducibility across numpy, random, torch and cudnn."""
    seed = int(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False


def worker_init_fn(worker_id):
    """Initialize worker with reproducible random state."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def calculate_metrics(y_true, y_pred):
    """计算并返回一系列回归评估指标。"""
    y_true = y_true.detach().cpu().numpy().flatten()
    y_pred = y_pred.detach().cpu().numpy().flatten()
    epsilon = 1e-8

    mae = np.mean(np.abs(y_true - y_pred))

    nonzero_mask = np.abs(y_true) >= 6
    mape = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100 if np.any(nonzero_mask) else np.nan

    numerator_smape = np.abs(y_pred - y_true)
    denominator_smape = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape = np.mean(numerator_smape / (denominator_smape + epsilon)) * 100
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2_nse = 1 - (ss_res / (ss_tot + epsilon))

    mean_true, mean_pred = np.mean(y_true), np.mean(y_pred)
    std_true, std_pred = np.std(y_true), np.std(y_pred)
    
    r = np.corrcoef(y_true, y_pred)[0, 1] if std_true > epsilon and std_pred > epsilon and len(y_true) > 1 else 0.0
    
    alpha = std_pred / (std_true + epsilon)
    beta = mean_pred / (mean_true + epsilon)
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

    return {"MAE": mae, "MAPE": mape, "SMAPE": smape, "R2": r2_nse, "NSE": r2_nse, "KGE": kge}

def save_prediction_records(records, csv_path):
    """保存验证集预测记录到 CSV，四列：eventid, time, true, pred"""
    if not records:
        print("Warning: 无验证预测记录可保存。")
        return
    fieldnames = ['eventid', 'time', 'obs', 'pred']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def format_timestamp_for_csv(ts) -> str:
    """统一时间格式，确保 CSV 中至少保留到秒。"""
    if ts is None:
        return ''
    try:
        dt = pd.to_datetime(ts, errors='raise')
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    except Exception:
        return str(ts)


class RainfallWindowDataset(Dataset):
    """从 .pt 数据中构建固定长度窗口，并可灵活挑选帧与标签。"""

    def __init__(
        self,
        pt_file_path,
        stack_window=15,
        event_ids_to_use=None,
        time_range=None,
        within_range=True,
        label_frame_index=None,
        label_use_mean=True,
        selected_frame_indices=None,
    ):
        """
        Args:
            pt_file_path: `.pt` 数据路径。
            stack_window: 每个窗口的帧数。
            event_ids_to_use: 仅处理指定事件 ID。
            time_range: (start, end) 时间过滤范围。
            within_range: True 选择范围内，False 选择范围外。
            label_frame_index: 指定使用窗口中第几帧的标签(1-based)。
            label_use_mean: 为 True 时，使用窗口均值作为标签。
            selected_frame_indices: 列表，仅保留窗口中这些帧做训练 (1-based)。
        """
        print(f"加载数据: {pt_file_path}")
        data = torch.load(pt_file_path, weights_only=False)
        # # 检查必须的键并给出明确的错误信息，避免误导性的键名提示
        # if 'images' not in data or 'labels' not in data:
        #     raise KeyError("数据文件必须包含 'images' 和 'labels' 键")

        all_events = data.get('event', None)
        times = data.get('time', None)
        # if all_events is None:
        #     raise KeyError("数据文件缺少 'event' 键 (请检查键名是否为 'event')")

        images, labels = data['images'], data['labels']

        self.stack_window = int(stack_window)
        self.label_use_mean = bool(label_use_mean)
        self.label_frame_index = None
        if label_frame_index is not None:
            raw_idx = int(label_frame_index)
            if raw_idx < 1 or raw_idx > self.stack_window:
                raise ValueError("label_frame_index 必须介于 1 和窗口长度之间")
            idx = raw_idx - 1
            if idx < 0 or idx >= self.stack_window:
                raise ValueError("label_frame_index 超出窗口范围")
            self.label_frame_index = idx
        if not self.label_use_mean and self.label_frame_index is None:
            raise ValueError("未开启均值标签时，必须指定 label_frame_index")

        if selected_frame_indices:
            processed = []
            for i in selected_frame_indices:
                raw_idx = int(i)
                if raw_idx < 1 or raw_idx > self.stack_window:
                    raise ValueError("selected_frame_indices 中存在超出窗口范围的帧索引")
                processed.append(raw_idx - 1)
            processed = sorted(set(processed))
            if not processed:
                raise ValueError("selected_frame_indices 不能为空")
            self.selected_frame_indices = processed
        else:
            self.selected_frame_indices = None
        self.effective_window_size = len(self.selected_frame_indices) if self.selected_frame_indices else self.stack_window
        
        self.images = torch.as_tensor(images).float()
        if self.images.max() > 2.0:
            self.images /= 255.0
        self.labels = torch.as_tensor(labels).float()
        all_events = np.array(all_events)
        
        # 1. 获取文件中所有唯一的事件字符串
        unique_events_in_file = sorted(list(np.unique(all_events)))
        events_to_process = []

        if event_ids_to_use:
            print(f"正在筛选事件，以匹配指定的数字 ID: {event_ids_to_use}")
            target_event_id_set = set(event_ids_to_use)
            
            for event_str in unique_events_in_file:
                try:
                    # 使用正则表达式从 "Event 123" 这样的字符串中提取数字部分
                    match = re.search(r'\d+', str(event_str))
                    if match:
                        numeric_id = int(match.group(0))
                        # 检查提取出的数字ID是否在我们想要的目标集合中
                        if numeric_id in target_event_id_set:
                            events_to_process.append(event_str)
                except (ValueError, TypeError):
                    continue
            
            if not events_to_process:
                print(f"警告: 未能在数据中找到任何与数字ID {event_ids_to_use} 匹配的事件。")
            else:
                print(f"筛选完毕。将处理以下事件: {events_to_process}")

        else:
            # 如果用户未指定event_ids_to_use，则处理所有事件
            print("未指定 event ID，将处理文件中的所有事件。")
            events_to_process = unique_events_in_file
        
        self.times = times
        if time_range is not None and times is None:
            raise ValueError("提供了时间范围但数据文件中缺少时间信息。")

        # --- 窗口生成逻辑 ---
        self.window_indices = []
        self.window_event_ids = []
        self.window_times = []
        start_time = end_time = None
        if time_range is not None:
            start_time, end_time = time_range
            print(f"按时间范围划分帧（within_range={within_range}）")

        def _append_window(window_indices, event_id):
            self.window_indices.append(list(window_indices))
            self.window_event_ids.append(event_id)
            if times is not None:
                self.window_times.append(times[window_indices[0]])
            else:
                self.window_times.append(None)

        for event_id in events_to_process:
            event_frame_indices = np.where(all_events == event_id)[0]

            if time_range is not None and times is not None:
                segments = []
                current_segment = []
                for idx in event_frame_indices:
                    ts = times[idx]
                    in_range = start_time <= ts <= end_time
                    use_frame = in_range if within_range else not in_range
                    if use_frame:
                        current_segment.append(int(idx))
                    else:
                        if current_segment:
                            segments.append(current_segment)
                            current_segment = []
                if current_segment:
                    segments.append(current_segment)
            else:
                segments = [event_frame_indices.tolist()]

            for segment in segments:
                if not segment:
                    continue

                full_window_count = len(segment) // self.stack_window
                for window_idx in range(full_window_count):
                    start_idx = window_idx * self.stack_window
                    window = segment[start_idx : start_idx + self.stack_window]
                    _append_window(window, event_id)

                remainder = len(segment) % self.stack_window
                if remainder != 0:
                    tail_frames = segment[-remainder:]
                    padded_window = list(tail_frames)
                    while len(padded_window) < self.stack_window:
                        needed = self.stack_window - len(padded_window)
                        padded_window.extend(tail_frames[:needed])
                    _append_window(padded_window[:self.stack_window], event_id)



        if not self.window_indices:
            raise RuntimeError("未能从数据中生成任何窗口样本。请检查 'event_ids_to_use' 是否正确或数据是否充足。")
            
        print(f"构建完毕：总共生成 {len(self.window_indices)} 个 {self.stack_window}s 窗口样本。")

    def __len__(self):
        return len(self.window_indices)

    def __getitem__(self, idx):
        frame_indices = self.window_indices[idx]
        
        frames_tensor_full = self.images[frame_indices]
        labels_tensor_full = self.labels[frame_indices]

        if self.selected_frame_indices:
            frames_tensor = frames_tensor_full[self.selected_frame_indices]
        else:
            frames_tensor = frames_tensor_full

        num_frames, C, H, W = frames_tensor.shape
        stacked_frames = frames_tensor.reshape(num_frames * C, H, W)

        time_value = self.window_times[idx]
        if self.label_frame_index is not None:
            label_idx = min(self.label_frame_index, labels_tensor_full.shape[0] - 1)
            label_value = labels_tensor_full[label_idx].unsqueeze(0)
            if self.times is not None:
                label_time_global_idx = frame_indices[label_idx]
                time_value = self.times[label_time_global_idx]
        elif self.label_use_mean:
            label_value = labels_tensor_full.mean().unsqueeze(0)
        else:
            label_value = labels_tensor_full[0].unsqueeze(0)
            if self.times is not None:
                time_value = self.times[frame_indices[0]]

        meta = {
            'eventid': self.window_event_ids[idx],
            'time': time_value
        }
        return stacked_frames, label_value, meta

class PerFrameTransformSubset(Dataset):
    """一个包装器，为Subset中的每个样本的每一帧应用变换。"""
    def __init__(self, subset, transform=None, stack_window=10):
        self.subset = subset
        self.transform = transform
        self.frames_per_sample = stack_window

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        sample = self.subset[idx]
        if isinstance(sample, tuple) and len(sample) == 3:
            stacked_img, label, meta = sample
        else:
            stacked_img, label = sample
            meta = None
        if not self.transform:
            return stacked_img, label, meta

        C_per_frame = 3
        # [T*C, H, W] -> [T, C, H, W]
        unstacked = stacked_img.view(self.frames_per_sample, C_per_frame, stacked_img.shape[1], stacked_img.shape[2])
        
        # 应用变换到每一帧
        transformed_frames = torch.stack([self.transform(frame) for frame in unstacked])
        
        # [T, C, H, W] -> [T*C, H, W]
        stacked_proc = transformed_frames.view_as(stacked_img)
        
        return stacked_proc, label, meta


def collate_with_meta(batch):
    """自定义 collate：张量使用默认堆叠，元数据保留为 Python 对象列表。"""
    if not batch:
        raise ValueError("Empty batch in collate.")
    # 输入格式：(stacked_tensor, label_tensor, meta_dict)
    inputs = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    inputs_batch = default_collate(inputs)
    labels_batch = default_collate(labels)
    # 第三个元素可能不存在
    metas = [item[2] for item in batch] if len(batch[0]) >= 3 else None
    if metas is not None:
        return inputs_batch, labels_batch, metas
    return inputs_batch, labels_batch

def train_and_validate_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25, csv_path=None, best_model_dir=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    history = {'all_metrics': []}
    best_mape = 80
    best_loss = 10
    best_state_dict = None
    best_artifact_base = None
    best_val_records = []
    best_train_records = []
    
    print(f"开始在 {device} 上训练...")

    for epoch in range(num_epochs):
        # --- 训练 ---
        model.train()
        all_train_labels, all_train_preds = [], []
        epoch_train_records = []
        for batch in train_loader:
            if len(batch) == 3:
                inputs, labels, metas = batch
            else:
                inputs, labels = batch
                metas = None
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels.view(-1, 1))
            loss.backward()
            optimizer.step()
            all_train_labels.append(labels.view(-1, 1))
            all_train_preds.append(outputs)
            
            # 记录训练集每个样本的 event/time/true/pred
            bsize = labels.shape[0]
            true_list = labels.view(-1).detach().cpu().tolist()
            pred_list = outputs.view(-1).detach().cpu().tolist()
            if metas is not None:
                for i in range(bsize):
                    m = metas[i]
                    ev = m.get('eventid') if isinstance(m, dict) else ''
                    ts = m.get('time') if isinstance(m, dict) else ''
                    epoch_train_records.append({
                        'eventid': ev if ev is not None else '',
                        'time': format_timestamp_for_csv(ts),
                        'obs': true_list[i],
                        'pred': pred_list[i],
                    })
            else:
                for i in range(bsize):
                    epoch_train_records.append({
                        'eventid': '',
                        'time': '',
                        'obs': true_list[i],
                        'pred': pred_list[i],
                    })
        
        # --- 验证 ---
        model.eval()
        all_val_labels, all_val_preds = [], []
        with torch.no_grad():
            epoch_val_records = []
            for batch in val_loader:
                if len(batch) == 3:
                    inputs, labels, metas = batch
                else:
                    inputs, labels = batch
                    metas = None
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                all_val_labels.append(labels.view(-1, 1))
                all_val_preds.append(outputs)

                # 记录每个样本的 event/time/true/pred
                bsize = labels.shape[0]
                true_list = labels.view(-1).detach().cpu().tolist()
                pred_list = outputs.view(-1).detach().cpu().tolist()
                if metas is not None:
                    for i in range(bsize):
                        m = metas[i]
                        ev = m.get('eventid') if isinstance(m, dict) else ''
                        ts = m.get('time') if isinstance(m, dict) else ''
                        epoch_val_records.append({
                            'eventid': ev if ev is not None else '',
                            'time': format_timestamp_for_csv(ts),
                            'obs': true_list[i],
                            'pred': pred_list[i],
                        })
                else:
                    for i in range(bsize):
                        epoch_val_records.append({
                            'eventid': '',
                            'time': '',
                            'obs': true_list[i],
                            'pred': pred_list[i],
                        })

        # --- 计算指标 ---
        all_train_labels_tensor = torch.cat(all_train_labels)
        all_train_preds_tensor = torch.cat(all_train_preds)
        train_metrics = calculate_metrics(all_train_labels_tensor, all_train_preds_tensor)
        train_metrics['loss'] = criterion(all_train_preds_tensor, all_train_labels_tensor).item()

        all_val_labels_tensor = torch.cat(all_val_labels)
        all_val_preds_tensor = torch.cat(all_val_preds)
        val_metrics = calculate_metrics(all_val_labels_tensor, all_val_preds_tensor)
        val_metrics['loss'] = criterion(all_val_preds_tensor, all_val_labels_tensor).item()
        
        print(f"--- Epoch {epoch+1}/{num_epochs} ---")
        print(f"训练损失: {train_metrics['loss']:.4f} | 验证损失: {val_metrics['MAE']:.4f}")
        print(f"验证 MAPE: {val_metrics.get('MAPE', float('nan')):.2f}% | 验证 NSE: {val_metrics.get('NSE', float('nan')):.4f} | 验证 KGE: {val_metrics.get('KGE', float('nan')):.4f}")
        
        scheduler.step(val_metrics['loss'])

        # --- 保存最佳模型 (基于验证集 MAPE) ---
        current_mape = val_metrics.get('MAPE', float('inf'))
        current_loss = val_metrics.get('MAE', float('inf'))
        current_nse = val_metrics.get('NSE', float('inf'))
        if current_mape < best_mape:
            best_mape = current_mape
            best_loss = current_loss
            best_nse = current_nse
            best_artifact_base = f"stage2_Val({val_event_id})_WRR23_Night_epoch{epoch+1}_MAPE{best_mape:.2f}_MAE{best_loss:.2f}_NSE{best_nse:.2f}"
            # 存储当前最佳的权重（复制到CPU，避免后续训练修改）
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_records = list(epoch_val_records)
            best_train_records = list(epoch_train_records)

        # --- 记录日志 ---
        row = {'epoch': epoch + 1}
        row.update({f'train_{k}': v for k, v in train_metrics.items()})
        row.update({f'val_{k}': v for k, v in val_metrics.items()})
        history['all_metrics'].append(row)
        print(model.temporal_attn.weight.data.abs().mean())


    # 训练结束后统一保存最佳权重与训练/验证预测
    if best_state_dict is not None:
        os.makedirs(best_model_dir, exist_ok=True)
        model_path = os.path.join(best_model_dir, f"{best_artifact_base}.pth")
        torch.save(best_state_dict, model_path)
        print(f"最终最佳模型已保存: {model_path}")
        
        # 保存验证集预测
        val_pred_csv_path = os.path.join(best_model_dir, f"{best_artifact_base}_val_preds.csv")
        save_prediction_records(best_val_records, val_pred_csv_path)
        print(f"最佳验证预测已保存: {val_pred_csv_path}")
        
        # 保存训练集预测
        train_pred_csv_path = os.path.join(best_model_dir, f"{best_artifact_base}_train_preds.csv")
        save_prediction_records(best_train_records, train_pred_csv_path)
        print(f"最佳训练预测已保存: {train_pred_csv_path}")

    print("\n训练完成。")
    if csv_path and history['all_metrics']:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=history['all_metrics'][0].keys())
            writer.writeheader()
            writer.writerows(history['all_metrics'])
        print(f"训练过程指标已保存到 {csv_path}")
    return history

if __name__ == '__main__':
    import sys
    import argparse
    
    # 添加命令行参数支持
    parser = argparse.ArgumentParser(description='Night irCNN Stage2 Training with Cross-Validation')
    parser.add_argument('--val-event-id', type=int, default=7, 
                        help='Event ID to use as validation set (default: 7)')
    args = parser.parse_args()
    
    ALL_EVENT_IDS = [7, 8, 9, 10, 11, 12]  # 所有可用的事件ID
    val_event_id = args.val_event_id
    
    if val_event_id not in ALL_EVENT_IDS:
        raise ValueError(f"val_event_id {val_event_id} 不在可用事件中: {ALL_EVENT_IDS}")
    
    # 计算训练集事件ID（所有事件除去验证集）
    train_event_ids_param = [e for e in ALL_EVENT_IDS if e != val_event_id]
    
    # --- 1. 参数设置 ---
    data_path = r'Train_data\0-Processed_data\WRR23_night2.pt'
    # 你可以在这里自定义保存路径
    out_dir = r'Rain_estimate\train_logs3'  # 结果保存目录
    best_strategy1_model_path = None
    os.makedirs(out_dir, exist_ok=True)
    nowstr = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    best_model_dir = out_dir
    csv_path = os.path.join(out_dir, f'stage2_Val({val_event_id})_WRR23_night.csv')
    
    strategy = 'fine_tune_last_block'     # 可选 'train_all' 或 'fine_tune_last_block'
    stack_window = 15
    LABEL_FRAME_INDEX = None       # 1-based; 设为 None 表示不使用单帧标签
    LABEL_USE_MEAN = True      # True 时取窗口均值
    SELECTED_FRAME_INDICES = None  # 例如 [4, 5, 7, 9, 11]
    if LABEL_FRAME_INDEX is None and not LABEL_USE_MEAN:
        raise ValueError("当未开启均值标签时，必须指定 LABEL_FRAME_INDEX")
    effective_stack_window = len(SELECTED_FRAME_INDICES) if SELECTED_FRAME_INDICES else stack_window
    
    # --- 2. 选择数据集划分策略 ---
    # 策略 1: 'by_event_id' -> 根据指定的 event ID 列表严格划分训练集和验证集。
    # 策略 2: 'random_split' -> 从一个 event 池中加载数据，然后对生成的窗口按比例随机切分。
    # 策略 3: 'time_range_split' -> 根据时间范围划分训练集和验证集。
    # -------------------------------------------------------------------------
    SPLIT_STRATEGY = 'by_event_id'
    # =========================================================================

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"未找到数据文件: {data_path}")

    # ----- 设置随机种子以保证可复现 -----
    SEED = 42
    set_seed(SEED)
    print(f"随机种子已设置为 {SEED}。")

    # --- 3. 定义图像变换 ---
    train_transform = transforms.Compose([
        #transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # --- 4. 根据所选策略加载和划分数据 ---
    
    # *****************************************************************
    # **                  情况一: 按 Event ID 严格划分                 **
    # *****************************************************************
    if SPLIT_STRATEGY == 'by_event_id':
        print("\n--- 使用策略: 按 Event ID 划分 ---")
        # 使用命令行参数动态设置训练和验证集
        train_event_ids = train_event_ids_param
        val_event_ids = [val_event_id]

        print("\n--- 正在创建训练数据集 ---")
        train_full_dataset = RainfallWindowDataset(
            pt_file_path=data_path,
            stack_window=stack_window,
            event_ids_to_use=train_event_ids,
            label_frame_index=LABEL_FRAME_INDEX,
            label_use_mean=LABEL_USE_MEAN,
            selected_frame_indices=SELECTED_FRAME_INDICES
        )
        
        print("\n--- 正在创建验证数据集 ---")
        val_full_dataset = RainfallWindowDataset(
            pt_file_path=data_path,
            stack_window=stack_window,
            event_ids_to_use=val_event_ids,
            label_frame_index=LABEL_FRAME_INDEX,
            label_use_mean=LABEL_USE_MEAN,
            selected_frame_indices=SELECTED_FRAME_INDICES
        )
        
        # 直接应用变换，无需随机划分
        train_dataset = PerFrameTransformSubset(train_full_dataset, transform=train_transform, stack_window=train_full_dataset.effective_window_size)
        val_dataset = PerFrameTransformSubset(val_full_dataset, transform=val_transform, stack_window=val_full_dataset.effective_window_size)

    # *****************************************************************
    # **              情况二: 从 Event 池随机划分窗口           **
    # *****************************************************************
    elif SPLIT_STRATEGY == 'random_split':
        print("\n--- 使用策略: 从 Event 池随机划分窗口 ---")
        # 定义要加载的所有 event，这些事件中的数据将被混合后随机切分
        events_for_this_run = [1,2,3,4,5,6]
        
        # 加载包含所有指定 event 的完整窗口数据集
        print("\n--- 正在创建总数据集 ---")
        full_dataset = RainfallWindowDataset(
            pt_file_path=data_path,
            stack_window=stack_window,
            event_ids_to_use=events_for_this_run,
            label_frame_index=LABEL_FRAME_INDEX,
            label_use_mean=LABEL_USE_MEAN,
            selected_frame_indices=SELECTED_FRAME_INDICES
        )
        
        # 随机划分数据集为训练集和验证集
        train_size = int(0.75 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        generator = torch.Generator().manual_seed(SEED)
        train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)
        print(f"\n数据集已随机划分为: {len(train_subset)}个训练窗口, {len(val_subset)}个验证窗口。")

        # 为训练集和验证集应用各自的转换流程
        frames_per_sample = full_dataset.effective_window_size
        train_dataset = PerFrameTransformSubset(train_subset, transform=train_transform, stack_window=frames_per_sample)
        val_dataset = PerFrameTransformSubset(val_subset, transform=val_transform, stack_window=frames_per_sample)

    elif SPLIT_STRATEGY == 'time_range_split':
        print("--- 使用策略: 按时间范围划分 ---")
        # 定义时间范围（验证集）：时间在此范围内的窗口为验证集，范围外的为训练集
        # 时间格式需要与 .pt 文件中 'time' 字段的格式一致
        time_range_start = pd.Timestamp('2020-06-26 17:27:00')
        time_range_end = pd.Timestamp('2020-06-26 17:42:00')
        
        if time_range_start is None or time_range_end is None:
            raise ValueError("请设置 time_range_start 和 time_range_end 来使用 'time_range_split' 策略。")
        
        print("--- 正在创建训练数据集（时间范围外）---")
        train_full_dataset = RainfallWindowDataset(
            pt_file_path=data_path,
            stack_window=stack_window,
            event_ids_to_use=None,
            time_range=(time_range_start, time_range_end),
            within_range=False,  # 训练集：时间在范围外
            label_frame_index=LABEL_FRAME_INDEX,
            label_use_mean=LABEL_USE_MEAN,
            selected_frame_indices=SELECTED_FRAME_INDICES
        )
        
        print("\n--- 正在创建验证数据集（时间范围内）---")
        val_full_dataset = RainfallWindowDataset(
            pt_file_path=data_path,
            stack_window=stack_window,
            event_ids_to_use=None,
            time_range=(time_range_start, time_range_end),
            within_range=True,  # 验证集：时间在范围内
            label_frame_index=LABEL_FRAME_INDEX,
            label_use_mean=LABEL_USE_MEAN,
            selected_frame_indices=SELECTED_FRAME_INDICES
        )
        
        # 应用变换
        train_dataset = PerFrameTransformSubset(train_full_dataset, transform=train_transform, stack_window=train_full_dataset.effective_window_size)
        val_dataset = PerFrameTransformSubset(val_full_dataset, transform=val_transform, stack_window=val_full_dataset.effective_window_size)

    else:
        raise ValueError("无效的 SPLIT_STRATEGY。请选择 'by_event_id' 或 'random_split' 或 'time_range_split'。")

    # --- 检查数据集并创建 DataLoader ---
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("错误：训练集或验证集为空，请检查 event_ids 是否正确或数据是否充足。程序终止。")
        
    print(f"\n数据集准备完毕: {len(train_dataset)} 个训练样本, {len(val_dataset)} 个验证样本。")
    # 使用 generator 和 worker_init_fn 保证 DataLoader 的可复现性
    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn, generator=g, collate_fn=collate_with_meta)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0, pin_memory=True, worker_init_fn=worker_init_fn, collate_fn=collate_with_meta)

    # --- 模型、损失函数、优化器初始化 ---
    print("\n正在初始化模型...")
    model = irCNN(fine_tune_strategy=strategy, stack_window=effective_stack_window)

    if best_strategy1_model_path is None:
        print("使用ImageNet预训练权重")
    elif os.path.exists(best_strategy1_model_path):
        print(f"覆盖加载自定义权重: {best_strategy1_model_path}")
        ckpt = torch.load(best_strategy1_model_path)
        model.load_state_dict(ckpt, strict=False)
        # 加载 stage1 后仅保留骨干部分，对回归头重新随机初始化
        def _reset_linear(m: nn.Module):
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                    nn.init.uniform_(m.bias, -bound, bound)
        model.resnet.fc.apply(_reset_linear)
    else:
        print(f"警告: 指定的权重文件不存在，继续使用ImageNet权重: {best_strategy1_model_path}")

    criterion = nn.SmoothL1Loss()
    if strategy == 'fine_tune_last_block':
            params_to_update = [
                {'params': model.resnet.fc.parameters(), 'lr': 1e-4},
                {'params': model.temporal_attn.parameters(), 'lr': 1e-4},
                {'params': model.resnet.layer4.parameters(), 'lr': 1e-4}
            ]
            optimizer = optim.Adam(params_to_update, weight_decay=1e-4)
            print("优化器已配置差分学习率")
    else:
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
        print("优化器已为所有可训练参数配置统一学习率 ")
    scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)

    # --- 开始训练和验证 ---
    NUM_EPOCHS = 30
    history = train_and_validate_model(
        model, train_loader, val_loader, 
        criterion, optimizer, scheduler,
        num_epochs=NUM_EPOCHS, 
        csv_path=csv_path, 
        best_model_dir=best_model_dir
    )