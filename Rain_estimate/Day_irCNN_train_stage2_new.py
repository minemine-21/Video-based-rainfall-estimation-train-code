import os
import re
import sys
import argparse
import csv
import time
import random
import datetime
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data._utils.collate import default_collate
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
from Day_irCNN_stage2_new import DualMultiFrameNet


# ==========================================
# 1. 通用工具函数
# ==========================================
def set_seed(seed: int = 42):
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
	worker_seed = torch.initial_seed() % (2**32)
	np.random.seed(worker_seed)
	random.seed(worker_seed)


def calculate_metrics(y_true, y_pred):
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
	kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

	return {"MAE": mae, "MAPE": mape, "SMAPE": smape, "R2": r2_nse, "NSE": r2_nse, "KGE": kge}


def save_prediction_records(records, csv_path):
	"""将预测结果写入 CSV，包含 eventid/time/true/pred 四列。"""
	if not records:
		print("Warning: 无可保存的验证预测记录。")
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

	# 先处理常见空值
	if isinstance(ts, float) and np.isnan(ts):
		return ''

	try:
		# pandas/numpy 时间类型
		if isinstance(ts, (pd.Timestamp, np.datetime64, datetime.datetime)):
			dt = pd.to_datetime(ts, errors='raise')
		else:
			ts_str = str(ts).strip()
			if not ts_str:
				return ''

			# 统一分隔符，先做轻量标准化
			ts_str = ts_str.replace('/', '-')

			# 如果只到分钟，补齐秒位
			if re.fullmatch(r'\d{4}-\d{1,2}-\d{1,2}\s+\d{1,2}:\d{1,2}', ts_str):
				ts_str = f"{ts_str}:00"

			dt = pd.to_datetime(ts_str, errors='raise')

		if pd.isna(dt):
			return ''
		return pd.Timestamp(dt).strftime('%Y-%m-%d %H:%M:%S')
	except Exception:
		# 兜底：尽力从字符串补秒，避免原样写入 HH:MM 导致秒丢失
		ts_str = str(ts).strip().replace('/', '-')
		match = re.search(r'(\d{4}-\d{1,2}-\d{1,2})\s+(\d{1,2}:\d{1,2})(?!:)', ts_str)
		if match:
			return f"{match.group(1)} {match.group(2)}:00"
		return ts_str


# ==========================================
# 2. 数据集定义
# ==========================================
class DualRainfallWindowDataset(Dataset):
	"""同时加载 RGB / Rain 图像，并生成固定长度的时间窗口。"""

	def __init__(
		self,
		rgb_pt_path,
		rain_pt_path,
		stack_window=60,
		event_ids_to_use=None,
		time_range=None,
		within_range=True,
		skip_start_frames=0,
		label_frame_index=None,
		label_use_mean=True,
		selected_frame_indices=None,
	):
		rgb_paths = rgb_pt_path if isinstance(rgb_pt_path, (list, tuple)) else [rgb_pt_path]
		rain_paths = rain_pt_path if isinstance(rain_pt_path, (list, tuple)) else [rain_pt_path]
		if len(rgb_paths) != len(rain_paths):
			raise ValueError("RGB和雨痕pt路径数量不一致，必须成对提供。")

		print(f"加载 {len(rgb_paths)} 对双通道窗口数据...")
		for pair_i, (rp, mp) in enumerate(zip(rgb_paths, rain_paths), start=1):
			print(f"  第{pair_i}对: RGB={rp} | Rain={mp}")

		self.stack_window = int(stack_window)
		self.data_pairs = []

		self.label_use_mean = bool(label_use_mean)
		self.label_frame_index = None
		if label_frame_index is not None:
			label_raw = int(label_frame_index)
			if label_raw < 1 or label_raw > self.stack_window:
				raise ValueError("label_frame_index 必须位于 [1, stack_window]")
			self.label_frame_index = label_raw - 1
		if not self.label_use_mean and self.label_frame_index is None:
			raise ValueError("未使用均值标签时，必须指定 label_frame_index")

		if selected_frame_indices:
			processed = []
			for idx in selected_frame_indices:
				idx_raw = int(idx)
				if idx_raw < 1 or idx_raw > self.stack_window:
					raise ValueError("selected_frame_indices 中存在越界帧号")
				processed.append(idx_raw - 1)
			processed = sorted(set(processed))
			if not processed:
				raise ValueError("selected_frame_indices 不能为空")
			self.selected_frame_indices = processed
		else:
			self.selected_frame_indices = None
		self.effective_window_size = len(self.selected_frame_indices) if self.selected_frame_indices else self.stack_window

		self.window_refs = []
		self.window_event_ids = []
		self.window_times = []
		start_time = end_time = None
		if time_range is not None:
			start_time, end_time = time_range
			print(f"按时间范围划分帧（within_range={within_range}）")

		def _append_window(pair_id, window_indices, event_id, pair_times):
			self.window_refs.append((pair_id, list(window_indices)))
			self.window_event_ids.append(event_id)
			if pair_times is not None:
				self.window_times.append(pair_times[window_indices[0]])
			else:
				self.window_times.append(None)

		for pair_id, (rgb_path, rain_path) in enumerate(zip(rgb_paths, rain_paths)):
			rgb_data = torch.load(rgb_path, map_location='cpu', weights_only=False)
			rain_data = torch.load(rain_path, map_location='cpu', weights_only=False)

			for key in ('images', 'labels', 'event'):
				if key not in rgb_data:
					raise KeyError(f"RGB数据缺少必要字段: {key}，文件: {rgb_path}")
			if 'images' not in rain_data:
				raise KeyError(f"雨痕数据缺少 'images' 字段，文件: {rain_path}")

			if len(rgb_data['images']) != len(rain_data['images']):
				raise ValueError(f"RGB与雨痕数据长度不一致: {rgb_path} vs {rain_path}")

			images_rgb = torch.as_tensor(rgb_data['images']).float()
			images_rain = torch.as_tensor(rain_data['images']).float()
			labels = torch.as_tensor(rgb_data['labels']).float()
			events = np.array(rgb_data['event'])
			times = rgb_data.get('time', None)

			if images_rgb.max() > 2.0:
				images_rgb = images_rgb / 255.0
			if images_rain.max() > 2.0:
				images_rain = images_rain / 255.0

			if time_range is not None and times is None:
				raise ValueError(f"提供了时间范围但数据集中缺少时间戳信息: {rgb_path}")

			self.data_pairs.append({
				'images_rgb': images_rgb,
				'images_rain': images_rain,
				'labels': labels,
				'times': times,
			})

			unique_events = sorted(list(np.unique(events)))
			events_to_process = []
			if event_ids_to_use:
				target_set = set(event_ids_to_use)
				for ev in unique_events:
					try:
						match = re.search(r'\d+', str(ev))
						if match and int(match.group(0)) in target_set:
							events_to_process.append(ev)
					except Exception:
						continue
			else:
				events_to_process = unique_events

			for ev in events_to_process:
				event_indices = np.where(events == ev)[0]

				if skip_start_frames > 0:
					event_indices = event_indices[skip_start_frames:]

				if len(event_indices) < self.stack_window:
					continue

				if time_range is not None and times is not None:
					segments = []
					current_segment = []
					for idx in event_indices:
						ts = times[idx]
						in_range = start_time <= ts <= end_time
						use_segment = in_range if within_range else not in_range
						if use_segment:
							current_segment.append(int(idx))
						else:
							if current_segment:
								segments.append(current_segment)
								current_segment = []
					if current_segment:
						segments.append(current_segment)
				else:
					segments = [event_indices.tolist()]

				for segment in segments:
					if not segment:
						continue

					full_window_count = len(segment) // self.stack_window
					for window_idx in range(full_window_count):
						start = window_idx * self.stack_window
						window = segment[start : start + self.stack_window]
						_append_window(pair_id, window, events[window[0]], times)

					remainder = len(segment) % self.stack_window
					if remainder != 0:
						tail_frames = segment[-remainder:]
						padded_window = list(tail_frames)
						while len(padded_window) < self.stack_window:
							needed = self.stack_window - len(padded_window)
							padded_window.extend(tail_frames[:needed])
						_append_window(pair_id, padded_window[:self.stack_window], events[padded_window[0]], times)

		if not self.window_refs:
			raise RuntimeError("未生成任何窗口样本，请检查事件或时间过滤条件。")

		print(f"构建完毕：{len(self.window_refs)} 个窗口样本。")


	def __len__(self):
		return len(self.window_refs)

	def __getitem__(self, idx):
		pair_id, frame_indices = self.window_refs[idx]
		pair_data = self.data_pairs[pair_id]
		frames_rgb_full = pair_data['images_rgb'][frame_indices]
		frames_rain_full = pair_data['images_rain'][frame_indices]
		labels_tensor_full = pair_data['labels'][frame_indices]
		pair_times = pair_data['times']

		if self.selected_frame_indices:
			frames_rgb = frames_rgb_full[self.selected_frame_indices]
			frames_rain = frames_rain_full[self.selected_frame_indices]
		else:
			frames_rgb = frames_rgb_full
			frames_rain = frames_rain_full

		num_frames, C, H, W = frames_rgb.shape
		stacked_rgb = frames_rgb.reshape(num_frames * C, H, W)
		stacked_rain = frames_rain.reshape(num_frames * C, H, W)

		selected_time = self.window_times[idx]
		if self.label_frame_index is not None:
			label_idx = min(self.label_frame_index, labels_tensor_full.shape[0] - 1)
			label_value = labels_tensor_full[label_idx].unsqueeze(0)
			if pair_times is not None:
				label_global_idx = frame_indices[label_idx]
				selected_time = pair_times[label_global_idx]
		elif self.label_use_mean:
			label_value = labels_tensor_full.mean().unsqueeze(0)
		else:
			label_value = labels_tensor_full[0].unsqueeze(0)
			if pair_times is not None:
				selected_time = pair_times[frame_indices[0]]

		meta = {
			"event_id": self.window_event_ids[idx],
			"time": selected_time
		}

		return (stacked_rgb, stacked_rain), label_value, meta


class DualPerFrameTransformSubset(Dataset):
	"""对窗口内每一帧分别应用 RGB / Rain 变换。"""

	def __init__(self, subset, rgb_transform=None, rain_transform=None, stack_window=15):
		self.subset = subset
		self.rgb_transform = rgb_transform
		self.rain_transform = rain_transform
		self.frames_per_sample = stack_window

	def __len__(self):
		return len(self.subset)

	def __getitem__(self, idx):
		sample = self.subset[idx]
		if len(sample) == 3:
			(stacked_rgb, stacked_rain), label, meta = sample
		else:
			(stacked_rgb, stacked_rain), label = sample
			meta = None
		rgb_c_per_frame = stacked_rgb.shape[0] // self.frames_per_sample
		rain_c_per_frame = stacked_rain.shape[0] // self.frames_per_sample

		if self.rgb_transform:
			unstacked_rgb = stacked_rgb.view(self.frames_per_sample, rgb_c_per_frame, stacked_rgb.shape[1], stacked_rgb.shape[2])
			transformed_rgb = torch.stack([self.rgb_transform(frame) for frame in unstacked_rgb])
			stacked_rgb = transformed_rgb.reshape(
				self.frames_per_sample * transformed_rgb.shape[1],
				transformed_rgb.shape[2],
				transformed_rgb.shape[3],
			)

		if self.rain_transform:
			unstacked_rain = stacked_rain.view(self.frames_per_sample, rain_c_per_frame, stacked_rain.shape[1], stacked_rain.shape[2])
			transformed_rain = torch.stack([self.rain_transform(frame) for frame in unstacked_rain])
			stacked_rain = transformed_rain.reshape(
				self.frames_per_sample * transformed_rain.shape[1],
				transformed_rain.shape[2],
				transformed_rain.shape[3],
			)

		return (stacked_rgb, stacked_rain), label, meta


def collate_with_meta(batch):
	"""Custom collate to keep metadata (e.g., timestamps) as Python objects."""
	if not batch:
		raise ValueError("Empty batch encountered during collate.")
	include_meta = len(batch[0]) == 3
	rgb_frames = [item[0][0] for item in batch]
	rain_frames = [item[0][1] for item in batch]
	labels = [item[1] for item in batch]
	rgb_batch = default_collate(rgb_frames)
	rain_batch = default_collate(rain_frames)
	label_batch = default_collate(labels)
	if include_meta:
		meta_list = [item[2] for item in batch]
		return (rgb_batch, rain_batch), label_batch, meta_list
	return (rgb_batch, rain_batch), label_batch


# ==========================================
# 3. 训练与验证循环
# ==========================================
def train_and_validate_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25, seed=42, csv_path=None, best_model_dir=None):
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model.to(device)

	def _unpack_batch(batch):
		if len(batch) == 3:
			(rgb_rain_pair, labels, meta) = batch
		else:
			(rgb_rain_pair, labels) = batch
			meta = None
		rgb_input, rain_input = rgb_rain_pair
		return rgb_input, rain_input, labels, meta

	history = {'all_metrics': []}
	best_mape = 80.0
	best_loss = 3.5
	best_nse = 0.8
	best_artifact_base = None
	best_state_dict = None
	best_val_records = []
	best_train_records = []

	print(f"开始在 {device} 上训练...")

	for epoch in range(num_epochs):
		model.train()
		all_train_labels, all_train_preds = [], []
		epoch_train_records = []
		for batch in train_loader:
			rgb_input, rain_input, labels, metas = _unpack_batch(batch)
			rgb_input = rgb_input.to(device)
			rain_input = rain_input.to(device)
			labels = labels.to(device)

			optimizer.zero_grad()
			outputs = model(rgb_input, rain_input)
			loss = criterion(outputs, labels.view(-1, 1))
			loss.backward()
			optimizer.step()

			all_train_labels.append(labels.view(-1, 1))
			all_train_preds.append(outputs)

			# 记录训练集每个样本的 event/time/true/pred
			batch_size = labels.shape[0]
			if metas is not None:
				batch_event_ids = []
				batch_times = []
				for sample_meta in metas:
					if isinstance(sample_meta, dict):
						batch_event_ids.append(sample_meta.get('event_id'))
						batch_times.append(sample_meta.get('time'))
					else:
						batch_event_ids.append(None)
						batch_times.append(None)
			else:
				batch_event_ids = [None] * batch_size
				batch_times = [None] * batch_size

			batch_true = labels.view(-1).detach().cpu().tolist()
			batch_pred = outputs.view(-1).detach().cpu().tolist()
			for ev, ts, true_v, pred_v in zip(batch_event_ids, batch_times, batch_true, batch_pred):
				epoch_train_records.append({
					'eventid': ev if ev is not None else '',
					'time': format_timestamp_for_csv(ts),
					'obs': true_v,
					'pred': pred_v,
				})

		model.eval()
		all_val_labels, all_val_preds = [], []
		epoch_val_records = []
		with torch.no_grad():
			for batch in val_loader:
				rgb_input, rain_input, labels, meta = _unpack_batch(batch)
				rgb_input = rgb_input.to(device)
				rain_input = rain_input.to(device)
				labels = labels.to(device)
				outputs = model(rgb_input, rain_input)
				all_val_labels.append(labels.view(-1, 1))
				all_val_preds.append(outputs)

				batch_size = labels.shape[0]
				if meta is not None:
					batch_event_ids = []
					batch_times = []
					for sample_meta in meta:
						if isinstance(sample_meta, dict):
							batch_event_ids.append(sample_meta.get('event_id'))
							batch_times.append(sample_meta.get('time'))
						else:
							batch_event_ids.append(None)
							batch_times.append(None)
				else:
					batch_event_ids = [None] * batch_size
					batch_times = [None] * batch_size

				batch_true = labels.view(-1).detach().cpu().tolist()
				batch_pred = outputs.view(-1).detach().cpu().tolist()
				for ev, ts, true_v, pred_v in zip(batch_event_ids, batch_times, batch_true, batch_pred):
					epoch_val_records.append({
						'eventid': ev if ev is not None else '',
						'time': format_timestamp_for_csv(ts),
						'obs': true_v,
						'pred': pred_v,
					})

		train_labels = torch.cat(all_train_labels)
		train_preds = torch.cat(all_train_preds)
		train_metrics = calculate_metrics(train_labels, train_preds)
		train_metrics['loss'] = criterion(train_preds, train_labels).item()

		val_labels = torch.cat(all_val_labels)
		val_preds = torch.cat(all_val_preds)
		val_metrics = calculate_metrics(val_labels, val_preds)
		val_metrics['loss'] = criterion(val_preds, val_labels).item()

		print(f"--- Epoch {epoch + 1}/{num_epochs} ---")
		print(f"训练损失: {train_metrics['loss']:.4f} | 验证损失: {val_metrics['MAE']:.4f}")
		print(f"验证 MAPE: {val_metrics.get('MAPE', float('nan')):.2f}% | 验证NSE: {val_metrics.get('NSE', float('nan')):.4f} | 验证 KGE: {val_metrics.get('KGE', float('nan')):.4f}")

		scheduler.step(val_metrics['loss'])

		row = {'epoch': epoch + 1, 'seed': seed}
		row.update({f'train_{k}': v for k, v in train_metrics.items()})
		row.update({f'val_{k}': v for k, v in val_metrics.items()})
		history['all_metrics'].append(row)

		current_mape = val_metrics.get('MAPE', float('inf'))
		current_loss = val_metrics.get('MAE', float('inf'))
		current_nse = val_metrics.get('NSE', float('inf'))
		if (current_mape < best_mape):
			best_mape = current_mape
			best_loss = current_loss
			best_nse = current_nse
			best_artifact_base = f"stage2_Val(1&7)_day_epoch{epoch + 1}_MAPE{best_mape:.2f}_MAE{best_loss:.2f}"
			best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
			best_val_records = list(epoch_val_records)
			best_train_records = list(epoch_train_records)

		if hasattr(model, 'temporal_attn'):
			print(f"Temporal Attn Mean Weight: {model.temporal_attn.weight.data.abs().mean():.4f}")

	if best_state_dict is not None:
		artifact_base = best_artifact_base or f"irCNN_Event1"
		save_dir = best_model_dir or os.getcwd()
		os.makedirs(save_dir, exist_ok=True)
		model_path = os.path.join(save_dir, f"{artifact_base}.pth")
		torch.save(best_state_dict, model_path)
		print(f"保存最终最佳模型: {model_path}")
		
		# 保存验证集预测
		val_pred_csv_path = os.path.join(save_dir, f"{artifact_base}_val_preds.csv")
		save_prediction_records(best_val_records, val_pred_csv_path)
		print(f"保存最佳验证预测: {val_pred_csv_path}")
		
		# 保存训练集预测
		train_pred_csv_path = os.path.join(save_dir, f"{artifact_base}_train_preds.csv")
		save_prediction_records(best_train_records, train_pred_csv_path)
		print(f"保存最佳训练预测: {train_pred_csv_path}")

	# if csv_path and history['all_metrics']:
	# 	with open(csv_path, 'w', newline='', encoding='utf-8') as f:
	# 		writer = csv.DictWriter(f, fieldnames=history['all_metrics'][0].keys())
	# 		writer.writeheader()
	# 		writer.writerows(history['all_metrics'])

	return history

# ==========================================
# 4. 主程序
# ==========================================
if __name__ == '__main__':
	# --- 基本配置 ---
	# 支持加载两对(或更多)pt数据：请保证一一对应且每对内部样本对齐
	data_pairs = [
		(r'Train_data\0-Processed_data\JOH_day_frame.pt', r'Train_data\0-Processed_data\JOH_day_mask.pt'),
		(r'Train_data\0-Processed_data\WRR23_day_frame.pt', r'Train_data\0-Processed_data\WRR23_day_mask.pt'),
	]
	rgb_data_paths = [p[0] for p in data_pairs]
	rain_data_paths = [p[1] for p in data_pairs]

	out_dir = r'Rain_estimate\train_logs_2'
	os.makedirs(out_dir, exist_ok=True)
	csv_path = os.path.join(out_dir, f'stage2_Val(1&7).csv')

	SPLIT_STRATEGY = 'by_event_id' # '' 或 'random_split' 或 'time_range_split'
	stack_window = 15
	
	# V2版本新增配置参数
	SKIP_START_FRAMES = 0  # 对 by_event_id 策略有效，跳过开头的帧数，例如30表示从第31帧开始
	LABEL_FRAME_INDEX = None        # 1-based；None 表示不强制单帧标签
	LABEL_USE_MEAN = True          # True 时使用窗口均值作为标签
	SELECTED_FRAME_INDICES = [4, 5, 7, 9, 11]  # 1-based; None 表示不筛选
	if LABEL_FRAME_INDEX is None and not LABEL_USE_MEAN:
		raise ValueError("未开启均值标签时，必须指定 LABEL_FRAME_INDEX")
	effective_stack_window = len(SELECTED_FRAME_INDICES) if SELECTED_FRAME_INDICES else stack_window

	best_model_dir = out_dir

	strategy = 'fine_tune_last_block'  # 'train_all' or 'fine_tune_last_block'
	rain_dim = 256
	stage1_weights_path = r'Rain_estimate\train_logs_2\stage1_Val(1&7)_day_Epoch_1_MAE2.88_MAPE19.86.pth'

	for rgb_path, rain_path in zip(rgb_data_paths, rain_data_paths):
		if not os.path.exists(rgb_path) or not os.path.exists(rain_path):
			raise FileNotFoundError(f"数据文件不存在，请检查路径: RGB={rgb_path}, Rain={rain_path}")

	SEED = 42
	set_seed(SEED)

	# --- 定义变换 ---
	rgb_transform = transforms.Compose([
		transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
	])

	def _ensure_1ch(x: torch.Tensor):
		if x.ndim == 2:
			x = x.unsqueeze(0)
		if x.shape[0] > 1:
			x = x[:1]
		return x

	def _scale_to_unit(x: torch.Tensor):
		if x.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
			x = x.float().div(255.0)
		else:
			m = float(x.max().item()) if x.numel() > 0 else 1.0
			if m > 1.0:
				x = x / 255.0
		return x

	rain_transform = transforms.Compose([
		transforms.Lambda(_ensure_1ch),
		transforms.ConvertImageDtype(torch.float32),
		transforms.Lambda(_scale_to_unit),
	])

	# --- 构建数据集 ---
	if SPLIT_STRATEGY == 'by_event_id':
		print("\n--- 策略: 按 Event ID 划分 ---")
		print(f"SKIP_START_FRAMES={SKIP_START_FRAMES}, LABEL_FRAME_INDEX={LABEL_FRAME_INDEX}, LABEL_USE_MEAN={LABEL_USE_MEAN}")
		train_event_ids = [2,3,4,6,8,9,10,11]
		val_event_ids = [1,7]


		train_full = DualRainfallWindowDataset(
			rgb_data_paths,
			rain_data_paths,
			stack_window, 
			event_ids_to_use=train_event_ids,
			skip_start_frames=SKIP_START_FRAMES,
			label_frame_index=LABEL_FRAME_INDEX,
			label_use_mean=LABEL_USE_MEAN,
			selected_frame_indices=SELECTED_FRAME_INDICES
		)
		val_full = DualRainfallWindowDataset(
			rgb_data_paths,
			rain_data_paths,
			stack_window, 
			event_ids_to_use= val_event_ids,
			skip_start_frames=SKIP_START_FRAMES,
			label_frame_index=LABEL_FRAME_INDEX,
			label_use_mean=LABEL_USE_MEAN,
			selected_frame_indices=SELECTED_FRAME_INDICES
		)

		train_dataset = DualPerFrameTransformSubset(train_full, rgb_transform, rain_transform, train_full.effective_window_size)
		val_dataset = DualPerFrameTransformSubset(val_full, rgb_transform, rain_transform, val_full.effective_window_size)

	elif SPLIT_STRATEGY == 'random_split':
		print("\n--- 策略: 随机划分 ---")
		print(f"LABEL_FRAME_INDEX={LABEL_FRAME_INDEX}, LABEL_USE_MEAN={LABEL_USE_MEAN}, SELECTED={SELECTED_FRAME_INDICES}")
		events_for_run = [1, 2, 3, 4, 5, 6]
		full_dataset = DualRainfallWindowDataset(
			rgb_data_paths,
			rain_data_paths,
			stack_window, 
			event_ids_to_use=events_for_run,
			label_frame_index=LABEL_FRAME_INDEX,
			label_use_mean=LABEL_USE_MEAN,
			selected_frame_indices=SELECTED_FRAME_INDICES
		)

		train_size = int(0.75 * len(full_dataset))
		val_size = len(full_dataset) - train_size
		generator = torch.Generator().manual_seed(SEED)
		train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)

		frames_per_sample = full_dataset.effective_window_size
		train_dataset = DualPerFrameTransformSubset(train_subset, rgb_transform, rain_transform, frames_per_sample)
		val_dataset = DualPerFrameTransformSubset(val_subset, rgb_transform, rain_transform, frames_per_sample)

	elif SPLIT_STRATEGY == 'time_range_split':
		print("\n--- 策略: 按时间范围划分 ---")
		print(f"LABEL_FRAME_INDEX={LABEL_FRAME_INDEX}, LABEL_USE_MEAN={LABEL_USE_MEAN}")
		time_start = pd.Timestamp('2020-06-26 17:27:00')
		time_end = pd.Timestamp('2020-06-26 17:42:00')
		
		for rgb_path in rgb_data_paths:
			meta = torch.load(rgb_path, map_location='cpu', weights_only=False)
			if meta.get('time', None) is None:
				raise ValueError(f"所选数据文件缺少 'time' 字段，无法按时间范围划分: {rgb_path}")

		train_full = DualRainfallWindowDataset(
			rgb_data_paths,
			rain_data_paths,
			stack_window,
			time_range=(time_start, time_end),
			within_range=False,
			label_frame_index=LABEL_FRAME_INDEX,
			label_use_mean=LABEL_USE_MEAN,
			selected_frame_indices=SELECTED_FRAME_INDICES
		)
		val_full = DualRainfallWindowDataset(
			rgb_data_paths,
			rain_data_paths,
			stack_window,
			time_range=(time_start, time_end),
			within_range=True,
			label_frame_index=LABEL_FRAME_INDEX,
			label_use_mean=LABEL_USE_MEAN,
			selected_frame_indices=SELECTED_FRAME_INDICES
		)

		train_dataset = DualPerFrameTransformSubset(train_full, rgb_transform, rain_transform, train_full.effective_window_size)
		val_dataset = DualPerFrameTransformSubset(val_full, rgb_transform, rain_transform, val_full.effective_window_size)
	else:
		raise ValueError(f"未知的 SPLIT_STRATEGY: {SPLIT_STRATEGY}")

	if len(train_dataset) == 0 or len(val_dataset) == 0:
		raise RuntimeError("训练/验证集为空，请检查划分策略。")

	g = torch.Generator()
	g.manual_seed(SEED)
	train_loader = DataLoader(
		train_dataset,
		batch_size=4,
		num_workers=0,
		shuffle=True,
		pin_memory=True,
		worker_init_fn=worker_init_fn,
		generator=g,
		collate_fn=collate_with_meta,
	)
	val_loader = DataLoader(
		val_dataset,
		batch_size=4,
		num_workers=0,
		shuffle=False,
		pin_memory=True,
		worker_init_fn=worker_init_fn,
		collate_fn=collate_with_meta,
	)

	print("\n初始化双流模型 DualMultiFrameNet ...")
	model = DualMultiFrameNet(fine_tune_strategy='train_all', stack_window=effective_stack_window, rain_dim=rain_dim, dropout_rate=0.6)

	use_stage1_pretrained = True
	if stage1_weights_path and os.path.exists(stage1_weights_path):
		try:
			ckpt = torch.load(stage1_weights_path, map_location='cpu')
			load_result = model.load_state_dict(ckpt, strict=False)
			print(f"已加载stage1权重: {stage1_weights_path}")
			print(f"missing_keys={len(load_result.missing_keys)}, unexpected_keys={len(load_result.unexpected_keys)}")
			# 仅保留 backbone 等共享部分的权重，强制将回归头随机初始化
			def _reset_regressor(m: nn.Module):
				if isinstance(m, nn.Linear):
					# 使用 Kaiming 初始化权重
					nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
					if m.bias is not None:
						fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
						bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
						nn.init.uniform_(m.bias, -bound, bound)
			model.regressor.apply(_reset_regressor)
			use_stage1_pretrained = True
		except Exception as e:
			print(f"加载stage1权重失败，错误: {e}，将使用ImageNet初始化。")
			use_stage1_pretrained = False
	else:
		print("未提供或未找到stage1权重，将使用ImageNet初始化。")

	if strategy == 'fine_tune_last_block':
		model.apply_fine_tune_strategy('fine_tune_last_block')
		layer4_params = list(model.rgb_encoder[7].parameters())
		param_groups = [
			{'params': layer4_params, 'lr': 5e-5},
			{'params': model.rain_encoder.parameters(), 'lr': 1e-4},
			{'params': model.temporal_attn.parameters(), 'lr': 1e-4},
			{'params': model.regressor.parameters(), 'lr': 1e-4},
		]
		optimizer = optim.Adam(param_groups, weight_decay=1e-4)
		print("优化器: fine_tune_last_block，仅训练 RGB encoder 的 layer4。")
	elif strategy == 'train_all':
		model.apply_fine_tune_strategy('train_all')
		param_groups = [
			{'params': model.rgb_encoder.parameters(), 'lr': 1e-4},
			{'params': model.rain_encoder.parameters(), 'lr': 1e-4},
			{'params': model.temporal_attn.parameters(), 'lr': 1e-4},
			{'params': model.regressor.parameters(), 'lr': 5e-4},
		]
		optimizer = optim.Adam(param_groups, weight_decay=1e-4)
		print("优化器: train_all，RGB encoder 全量训练。")
	else:
		raise ValueError(f"未知 strategy: {strategy}，可选 'fine_tune_last_block' 或 'train_all'")

	criterion = nn.SmoothL1Loss()

	scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=5)

	history = train_and_validate_model(
		model,
		train_loader,
		val_loader,
		criterion,
		optimizer,
		scheduler,
		num_epochs=10,
		seed=SEED,
		csv_path=csv_path,
		best_model_dir=best_model_dir
	)

	print("训练完成。")

