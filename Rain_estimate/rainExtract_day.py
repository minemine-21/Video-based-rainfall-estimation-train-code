import os
import glob
import argparse
import time
from collections import deque
from contextlib import nullcontext

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from RainExtractor import RainExtractor


class Config:
	# input/output
	INPUT_ROOT = r"Train_data\1-铁塔数据\1-雨痕测试\test"
	OUT_MASK_DIR = r'Train_data\1-铁塔数据\1-雨痕测试\test'
	OUT_OVERLAY_DIR = r'Train_data\1-铁塔数据\1-雨痕测试\test'
	OUT_FRAME_DIR = r'Train_data\1-铁塔数据\1-雨痕测试\test'

	# model
	CHECKPOINT_PATH = r'Rain_extract_new\checkpoints\extractor_epoch_50.pth'
	NC_OUT = 1
	NC_CH = 32

	# inference
	GPU_ID = 0
	VIS_THRESHOLD = 0.1
	PAD_DIVISOR = 64
	PATCH_SIZE = (256, 256)  # None to disable patch inference
	OVERLAP = 0
	PATCH_BATCH_SIZE = 0  # 0 means auto: try to use as much VRAM as possible
	AMP = True
	REDO = True

	# video
	OUTPUT_FPS = 1


def parse_args():
	parser = argparse.ArgumentParser(description='Batch rain extraction for videos (3-frame model).')
	parser.add_argument('--input_root', type=str, default=Config.INPUT_ROOT,
						help='Folder containing input videos')
	parser.add_argument('--out_mask_dir', type=str, default=Config.OUT_MASK_DIR,
						help='Folder to save *_mask.mp4')
	parser.add_argument('--out_overlay_dir', type=str, default=Config.OUT_OVERLAY_DIR,
						help='Folder to save *_overlay.mp4')
	parser.add_argument('--out_frame_dir', type=str, default=Config.OUT_FRAME_DIR,
						help='Folder to save *_frame.mp4')
	parser.add_argument('--ckpt', type=str, default=Config.CHECKPOINT_PATH)
	parser.add_argument('--gpu', type=int, default=Config.GPU_ID)
	parser.add_argument('--vis_th', type=float, default=Config.VIS_THRESHOLD)
	parser.add_argument('--pad', type=int, default=Config.PAD_DIVISOR)
	parser.add_argument('--patch', type=int, nargs=2, default=None,
						help='Patch size H W; omit to use Config.PATCH_SIZE')
	parser.add_argument('--overlap', type=int, default=Config.OVERLAP,
						help='Patch overlap in pixels')
	parser.add_argument('--patch_batch', type=int, default=Config.PATCH_BATCH_SIZE,
						help='Patch batch size; 0 means auto-max by VRAM')
	parser.add_argument('--amp', action='store_true', default=Config.AMP,
						help='Enable AMP on CUDA')
	parser.add_argument('--no-amp', dest='amp', action='store_false')
	parser.add_argument('--redo', action='store_true', default=Config.REDO,
						help='Overwrite existing outputs')
	parser.add_argument('--no-redo', dest='redo', action='store_false')
	return parser.parse_args()


def align_to_divisor(frame, divisor=64):
	"""Pad tensor so H, W are divisible by divisor."""
	if frame.dim() not in (4, 5):
		raise ValueError('Expected 4D or 5D tensor')

	if frame.dim() == 4:
		_, _, h, w = frame.shape
	else:
		_, _, _, h, w = frame.shape

	h_pad = int(np.ceil(h / divisor)) * divisor
	w_pad = int(np.ceil(w / divisor)) * divisor

	if h_pad == h and w_pad == w:
		return frame, 0, 0

	if frame.dim() == 4:
		padding = (0, w_pad - w, 0, h_pad - h)
	else:
		padding = (0, w_pad - w, 0, h_pad - h, 0, 0)

	frame_pad = F.pad(frame, padding, mode='replicate')
	return frame_pad, h_pad - h, w_pad - w


def _collect_patch_coords(h, w, patch_size, overlap):
	ph, pw = patch_size
	h_stride = ph - overlap if overlap else ph
	w_stride = pw - overlap if overlap else pw
	if h_stride <= 0 or w_stride <= 0:
		raise ValueError('Patch overlap must be smaller than patch size.')

	coords = []
	for h_idx in range(0, h, h_stride):
		for w_idx in range(0, w, w_stride):
			h_end = min(h_idx + ph, h)
			w_end = min(w_idx + pw, w)
			h_start = max(0, h_end - ph)
			w_start = max(0, w_end - pw)
			coords.append((h_start, h_end, w_start, w_end))
	return coords


def inference_patch_batched(model, x, patch_size, overlap=0, patch_batch_size=0, use_amp=True):
	"""Batched patch inference with adaptive OOM fallback to maximize VRAM usage."""
	if patch_size is None:
		with torch.inference_mode():
			autocast_ctx = torch.autocast('cuda') if (x.device.type == 'cuda' and use_amp) else nullcontext()
			with autocast_ctx:
				return model(x)

	b, _, _, h, w = x.shape
	output = torch.zeros((b, 1, h, w), device=x.device)
	coords = _collect_patch_coords(h, w, patch_size, overlap)
	patches = [x[:, :, :, hs:he, ws:we] for hs, he, ws, we in coords]

	max_try_batch = len(patches) if patch_batch_size <= 0 else min(patch_batch_size, len(patches))
	adaptive_batch = max(1, max_try_batch)

	i = 0
	while i < len(patches):
		current_bs = min(adaptive_batch, len(patches) - i)
		try:
			batch_tensor = torch.cat(patches[i:i + current_bs], dim=0)
			with torch.inference_mode():
				autocast_ctx = torch.autocast('cuda') if (x.device.type == 'cuda' and use_amp) else nullcontext()
				with autocast_ctx:
					out_batch = model(batch_tensor.contiguous())

			for j, (h_start, h_end, w_start, w_end) in enumerate(coords[i:i + current_bs]):
				output[:, :, h_start:h_end, w_start:w_end] = out_batch[j:j + 1]

			i += current_bs
			del batch_tensor, out_batch
		except RuntimeError as error:
			is_oom = 'out of memory' in str(error).lower()
			if not is_oom:
				raise
			if x.device.type == 'cuda':
				torch.cuda.empty_cache()
			if current_bs == 1:
				raise RuntimeError('OOM even with patch batch size = 1. Reduce --patch or disable --amp.') from error
			adaptive_batch = max(1, current_bs // 2)

	if torch.cuda.is_available():
		torch.cuda.empty_cache()
	return output


def build_overlay_rgb(center_rgb_01, mask_np, threshold):
	"""Overlay rain regions as pure red on normalized RGB image."""
	overlay = center_rgb_01.copy()
	rain_pixels = mask_np > threshold
	if rain_pixels.ndim == 3:
		rain_pixels = rain_pixels[:, :, 0]
	overlay[rain_pixels, 0] = 1.0
	overlay[rain_pixels, 1] = 0.0
	overlay[rain_pixels, 2] = 0.0
	return overlay


def list_videos(input_root):
	video_exts = ('*.mp4', '*.avi', '*.mov', '*.mkv')
	videos = []
	seen = set()
	for ext in video_exts:
		for path in glob.glob(os.path.join(input_root, ext)):
			# Windows glob matching is case-insensitive, so de-duplicate by normalized path.
			norm = os.path.normcase(os.path.normpath(path))
			if norm in seen:
				continue
			seen.add(norm)
			videos.append(path)
	return sorted(videos)


def iter_sampled_frames(video_path, target_fps=1):
	"""Stream frames sampled to target_fps (BGR uint8) to avoid high RAM usage."""
	cap = cv2.VideoCapture(video_path)
	if not cap.isOpened():
		raise RuntimeError(f'Failed to open video: {video_path}')

	src_fps = cap.get(cv2.CAP_PROP_FPS)
	if src_fps is None or src_fps <= 0:
		src_fps = float(target_fps)

	step = max(1, int(round(src_fps / target_fps)))
	frame_idx = 0

	try:
		while True:
			ret, frame_bgr = cap.read()
			if not ret:
				break
			if frame_idx % step == 0:
				yield frame_bgr
			frame_idx += 1
	finally:
		cap.release()


def create_video_writer(save_path, width, height, fps=1):
	os.makedirs(os.path.dirname(save_path), exist_ok=True)
	fourcc = cv2.VideoWriter_fourcc(*'mp4v')
	writer = cv2.VideoWriter(save_path, fourcc, float(fps), (width, height))
	if not writer.isOpened():
		raise RuntimeError(f'Failed to create video writer: {save_path}')
	return writer


def process_one_video(video_path, model, device, args, patch_size):
	video_name = os.path.splitext(os.path.basename(video_path))[0]
	mask_path = os.path.join(args.out_mask_dir, f'{video_name}_mask.mp4')
	overlay_path = os.path.join(args.out_overlay_dir, f'{video_name}_overlay.mp4')
	frame_path = os.path.join(args.out_frame_dir, f'{video_name}_frame.mp4')

	if not args.redo and all(os.path.exists(p) for p in [mask_path, overlay_path, frame_path]):
		print(f'  Skipped (already exists): {video_name}')
		return

	first_sampled_bgr = None
	sampled_count = 0
	for frm in iter_sampled_frames(video_path, target_fps=Config.OUTPUT_FPS):
		if first_sampled_bgr is None:
			first_sampled_bgr = frm
		sampled_count += 1

	if first_sampled_bgr is None or sampled_count < 3:
		print(f'  Skipped (not enough sampled frames): {video_name}')
		return

	h, w = first_sampled_bgr.shape[:2]
	mask_writer = create_video_writer(mask_path, w, h, fps=Config.OUTPUT_FPS)
	overlay_writer = create_video_writer(overlay_path, w, h, fps=Config.OUTPUT_FPS)
	frame_writer = create_video_writer(frame_path, w, h, fps=Config.OUTPUT_FPS)

	time_list = []
	frame_buffer = deque(maxlen=3)
	center = 0
	for sampled_bgr in iter_sampled_frames(video_path, target_fps=Config.OUTPUT_FPS):
		sampled_rgb = cv2.cvtColor(sampled_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
		frame_buffer.append(sampled_rgb)
		if len(frame_buffer) < 3:
			continue

		imgs_np = np.stack(list(frame_buffer), axis=0)
		tensor = torch.from_numpy(imgs_np).permute(3, 0, 1, 2).unsqueeze(0).float().to(device)
		tensor_pad, pad_h, pad_w = align_to_divisor(tensor, args.pad)

		t0 = time.time()
		pred = inference_patch_batched(
			model,
			tensor_pad,
			patch_size=patch_size,
			overlap=args.overlap,
			patch_batch_size=args.patch_batch,
			use_amp=args.amp
		)
		if pad_h or pad_w:
			pred = pred[:, :, :pred.shape[2] - pad_h, :pred.shape[3] - pad_w]
		time_list.append(time.time() - t0)

		mask_np = pred.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
		mask_bin = (mask_np > args.vis_th).astype(np.uint8)
		if mask_bin.ndim == 3 and mask_bin.shape[2] == 1:
			mask_bin = np.repeat(mask_bin, 3, axis=2)

		center_rgb = frame_buffer[1]
		overlay_rgb = build_overlay_rgb(center_rgb, mask_np, threshold=args.vis_th)

		mask_bgr_u8 = (mask_bin[:, :, ::-1] * 255).astype(np.uint8)
		overlay_bgr_u8 = (overlay_rgb[:, :, ::-1] * 255.0).astype(np.uint8)
		frame_bgr_u8 = (center_rgb[:, :, ::-1] * 255.0).astype(np.uint8)

		mask_writer.write(mask_bgr_u8)
		overlay_writer.write(overlay_bgr_u8)
		frame_writer.write(frame_bgr_u8)

		center += 1
		print(f'    {video_name}: frame {center}/{sampled_count - 2}', end='\r')

	mask_writer.release()
	overlay_writer.release()
	frame_writer.release()

	if time_list:
		avg_t = sum(time_list) / len(time_list)
		print(f'  Done: {video_name}, avg infer {avg_t:.4f}s/frame')


def run_batch(args):
	if torch.cuda.is_available():
		os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
		device = torch.device('cuda')
	else:
		print('CUDA not available, fallback to CPU.')
		device = torch.device('cpu')

	torch.backends.cudnn.benchmark = True
	if hasattr(torch, 'set_float32_matmul_precision'):
		torch.set_float32_matmul_precision('high')

	if not os.path.exists(args.ckpt):
		raise FileNotFoundError(f'Checkpoint not found: {args.ckpt}')

	model = RainExtractor(nc_out=Config.NC_OUT, nc_ch=Config.NC_CH).to(device)
	print(f'Loading checkpoint: {args.ckpt}')
	state = torch.load(args.ckpt, map_location=device)
	model.load_state_dict(state)
	model.eval()

	os.makedirs(args.out_mask_dir, exist_ok=True)
	os.makedirs(args.out_overlay_dir, exist_ok=True)
	os.makedirs(args.out_frame_dir, exist_ok=True)

	videos = list_videos(args.input_root)
	print(f'Found {len(videos)} videos in: {args.input_root}')
	if not videos:
		return

	patch_size = tuple(args.patch) if args.patch else Config.PATCH_SIZE
	print(f'Patch inference: size={patch_size}, overlap={args.overlap}, patch_batch={args.patch_batch}, amp={args.amp}')
	for idx, video_path in enumerate(videos, 1):
		print(f'[{idx}/{len(videos)}] Processing {os.path.basename(video_path)}')
		try:
			process_one_video(video_path, model, device, args, patch_size)
		except Exception as error:
			print(f'  Failed: {video_path}\n    Reason: {error}')


if __name__ == '__main__':
	args = parse_args()
	run_batch(args)
