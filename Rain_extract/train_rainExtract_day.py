import os
import glob
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import MultiStepLR

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_THIS_DIR.parent / 'Rain_extract'))

import utils  # type: ignore
from networks.RainExtractor_3f import RainExtractor  # type: ignore

# ==========================================
# 0. 视频列表配置 (请在此处直接编辑)
# ==========================================
# 如果列表为空 []，则自动扫描目录下所有子文件夹
TRAIN_POS_VIDEOS = []

TRAIN_NEG_VIDEOS = []

# ==========================================
# 1. 工具函数：对齐与形态学处理
# ==========================================
def refine_binary_mask(mask_01: torch.Tensor) -> torch.Tensor:
    """
    对离线二值mask进行形态学细化（腐蚀）。
    输入: [B, 1, H, W]，值为 0/1 或 0~1
    输出: [B, 1, H, W]，float32，值为 0/1
    """
    if mask_01.dim() != 4 or mask_01.size(1) != 1:
        raise ValueError(f"mask_01 must be [B,1,H,W], got {tuple(mask_01.shape)}")

    binary_mask = (mask_01 > 0.5).byte().cpu().numpy()  # [B, 1, H, W]
    b, _, h, w = binary_mask.shape
    eroded_list = []
    
    # 定义核
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 3))
    
    for i in range(b):
        # 取出单张掩膜 [H, W]
        mask = binary_mask[i, 0]
        
        # cv2腐蚀
        eroded = cv2.erode(mask, kernel, iterations=1)
        eroded_list.append(eroded)
        
    # 堆叠回 Tensor
    eroded_mask_np = np.stack(eroded_list, axis=0) # [B, H, W]
    
    # 转回 GPU Tensor, 并转为 float 供后续 loss 计算
    eroded_mask = (
        torch.from_numpy(eroded_mask_np)
        .unsqueeze(1)
        .float()
        .to(mask_01.device)
    )

    return eroded_mask

# ==========================================
# 2. 数据集定义
# ==========================================

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

class DualVideoDataset(Dataset):
    def __init__(self, pos_root, neg_root, pos_videos=None, neg_videos=None, seq_len=7, crop_size=128):
        self.seq_len = seq_len
        self.crop_size = crop_size
        
        # 处理正样本视频列表
        if pos_videos and len(pos_videos) > 0:
            pos_video_paths = [os.path.join(pos_root, v) for v in pos_videos]
            # 过滤不存在的路径
            pos_video_paths = [p for p in pos_video_paths if os.path.exists(p)]
            print(f"Selected {len(pos_video_paths)} Positive Videos from list.")
        else:
            # 自动扫描
            pos_video_paths = sorted(glob.glob(os.path.join(pos_root, '*')))
            pos_video_paths = [p for p in pos_video_paths if os.path.isdir(p)]
            print(f"Scanned {len(pos_video_paths)} Positive Videos from directory.")
            
        # 处理负样本视频列表    
        if neg_videos and len(neg_videos) > 0:
            neg_video_paths = [os.path.join(neg_root, v) for v in neg_videos]
            neg_video_paths = [p for p in neg_video_paths if os.path.exists(p)]
            print(f"Selected {len(neg_video_paths)} Negative Videos from list.")
        else:
            neg_video_paths = sorted(glob.glob(os.path.join(neg_root, '*')))
            neg_video_paths = [p for p in neg_video_paths if os.path.isdir(p)]
            print(f"Scanned {len(neg_video_paths)} Negative Videos from directory.")

        self.pos_samples = self._make_pos_samples(pos_video_paths)
        self.neg_samples = self._make_samples(neg_video_paths)
        print(f"Total Samples Generated: {len(self.pos_samples)} Positive, {len(self.neg_samples)} Negative.")

        if len(self.pos_samples) == 0:
            raise ValueError(
                "No positive samples found. Expect in each positive folder: "
                "digit-named rainy frames like 00000000.jpg/png and masks like 00000000_rain.png (same digits + '_rain')."
            )
        if len(self.neg_samples) == 0:
            raise ValueError(
                "No negative samples found. Expect in each negative folder: digit-named frames like 00000000.jpg/png."
            )

    def _iter_digit_frames(self, folder: str):
        for name in os.listdir(folder):
            full = os.path.join(folder, name)
            if not os.path.isfile(full):
                continue
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext not in IMG_EXTS:
                continue
            if not stem.isdigit():
                continue
            yield int(stem), stem, full

    def _find_mask_for_stem(self, folder: str, stem_digits: str):
        # Only support: <digits>_rain.<ext>
        preferred = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        for ext in preferred:
            if ext not in IMG_EXTS:
                continue
            p = os.path.join(folder, f"{stem_digits}_rain{ext}")
            if os.path.exists(p):
                return p
        return None

    def _make_pos_samples(self, video_paths):
        """Positive samples: rainy frames are <digits>.<ext>, masks are <digits>_rain.<ext> in same folder."""
        samples = []
        for vid in video_paths:
            pairs = []  # list of (idx_int, rain_path, mask_path)
            for idx_int, stem_digits, rain_path in self._iter_digit_frames(vid):
                mask_path = self._find_mask_for_stem(vid, stem_digits)
                if mask_path is None:
                    continue
                pairs.append((idx_int, rain_path, mask_path))

            pairs.sort(key=lambda x: x[0])

            if len(pairs) < self.seq_len:
                continue

            for i in range(len(pairs) - self.seq_len + 1):
                window = pairs[i : i + self.seq_len]
                idx0 = window[0][0]
                if any(window[j][0] != idx0 + j for j in range(self.seq_len)):
                    continue
                frame_paths = [p[1] for p in window]
                center_mask_path = window[self.seq_len // 2][2]
                samples.append((frame_paths, center_mask_path))

        return samples

    def _make_samples(self, video_paths):
        samples = []
        for vid in video_paths:
            frames = [(idx, path) for idx, stem, path in self._iter_digit_frames(vid)]
            frames.sort(key=lambda x: x[0])
            if len(frames) < self.seq_len:
                continue
            for i in range(len(frames) - self.seq_len + 1):
                window = frames[i : i + self.seq_len]
                idx0 = window[0][0]
                if any(window[j][0] != idx0 + j for j in range(self.seq_len)):
                    continue
                samples.append([p[1] for p in window])
        return samples

    def _load_mask(self, mask_path: str):
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            return None
        m = (m.astype(np.float32) / 255.0)
        m = (m > 0.5).astype(np.float32)  # force binary
        return m  # [H, W]

    def _load_clip(self, frame_paths):
        clip = []
        for p in frame_paths:
            img = cv2.imread(p)
            if img is None: continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            clip.append(img)
        if len(clip) < len(frame_paths): return None # Skip bad clips
        return clip

    def _crop(self, clip, mask=None):
        h, w, c = clip[0].shape
        th, tw = self.crop_size, self.crop_size
        if w < tw or h < th:
            clip = [cv2.resize(img, (tw, th)) for img in clip]
            clip_np = np.stack(clip, axis=0)
            if mask is None:
                return clip_np
            mask_rs = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)
            return clip_np, mask_rs
        x1 = random.randint(0, w - tw)
        y1 = random.randint(0, h - th)
        new_clip = [img[y1:y1+th, x1:x1+tw, :] for img in clip]
        clip_np = np.stack(new_clip, axis=0)
        if mask is None:
            return clip_np
        mask_crop = mask[y1:y1+th, x1:x1+tw]
        return clip_np, mask_crop

    def __len__(self):
        return max(len(self.pos_samples), len(self.neg_samples))

    def __getitem__(self, idx):
        idx_pos = idx % len(self.pos_samples)
        idx_neg = random.randint(0, len(self.neg_samples) - 1)

        pos_frame_paths, pos_mask_path = self.pos_samples[idx_pos]
        clip_pos = self._load_clip(pos_frame_paths)
        mask_pos = self._load_mask(pos_mask_path)
        clip_neg = self._load_clip(self.neg_samples[idx_neg])

        if clip_pos is None or clip_neg is None or mask_pos is None:
            return self.__getitem__(random.randint(0, self.__len__()-1)) # Retry

        clip_pos_np, mask_pos_np = self._crop(clip_pos, mask=mask_pos)
        clip_neg_np = self._crop(clip_neg)

        clip_pos_t = torch.from_numpy(clip_pos_np).permute(3, 0, 1, 2).contiguous().float()
        clip_neg_t = torch.from_numpy(clip_neg_np).permute(3, 0, 1, 2).contiguous().float()
        mask_pos_t = torch.from_numpy(mask_pos_np).unsqueeze(0).contiguous().float()  # [1, H, W]

        return clip_pos_t, mask_pos_t, clip_neg_t

# ==========================================
# 4. 训练主循环
# ==========================================

def train(opts):
    # --- A. 加载 Student 模型 ---
    print("Initializing RainExtractor (Student)...")
    # 修改 nc_out=1 以配合 BCELoss
    student_net = RainExtractor(nc_out=1, nc_ch=32).cuda().train()
    optimizer = optim.Adam(student_net.parameters(), lr=opts.lr)
    
    #LR Scheduler: 在第20和40个epoch时，将学习率衰减为原来的0.1倍
    scheduler = MultiStepLR(optimizer, milestones=[20, 40], gamma=0.1)
    
    # --- B. 数据加载 ---
    # 传入全局配置的视频列表
    dataset = DualVideoDataset(opts.pos_dir, opts.neg_dir, 
                               pos_videos=TRAIN_POS_VIDEOS, 
                               neg_videos=TRAIN_NEG_VIDEOS,
                               seq_len=opts.seq_len,
                               crop_size=opts.crop_size)
    loader = DataLoader(dataset, batch_size=opts.batch_size, shuffle=True, num_workers=4, drop_last=True)
    # 使用 BCELoss
    criterion = nn.BCELoss()
    
    # --- D. TensorBoard & 日志设置 ---
    log_dir = os.path.join(opts.save_dir, 'logs')
    writer = SummaryWriter(log_dir)
    print(f"TensorBoard logging to {log_dir}")
    
    vis_dir = os.path.join(opts.save_dir, 'visual_logs')
    if not os.path.exists(vis_dir): os.makedirs(vis_dir)

    print(f"Start Training for {opts.epochs} epochs...")
    
    global_step = 0
    
    for epoch in range(opts.epochs):
        for i, (imgs_pos, masks_pos, imgs_neg) in enumerate(loader):
            imgs_pos = imgs_pos.cuda()
            imgs_neg = imgs_neg.cuda()
            masks_pos = masks_pos.cuda()  # [B, 1, H, W]

            # 离线标签：默认直接使用
            clean_rain_gt = masks_pos

            # -------------------------------------------------------
            # Student 推理与 Loss
            # -------------------------------------------------------
            optimizer.zero_grad()
            
            imgs_pos_student = imgs_pos
            imgs_neg_student = imgs_neg
            # (1) 正样本路径: 输入简单雨图，学习提取 clean_rain_gt (二值)
            pred_pos = student_net(imgs_pos_student)
            
            # (2) 负样本路径: 输入复杂无雨图，必须输出 全0
            pred_neg = student_net(imgs_neg_student)
            
            # --- Loss 计算 ---
            # L_pos: 拟合内容 (二值掩膜拟合)
            loss_pos = criterion(pred_pos, clean_rain_gt)
            
            # L_neg: 强力抑制误检 (全0约束)
            loss_neg = criterion(pred_neg, torch.zeros_like(pred_neg))
            
            # 总 Loss (权重可调)
            total_loss = loss_pos + 2 * loss_neg
            
            total_loss.backward()
            optimizer.step()
            
            # --- TensorBoard 记录 scalars ---
            global_step += 1
            if global_step % 10 == 0:
                writer.add_scalar('Loss/Total', total_loss.item(), global_step)
                writer.add_scalar('Loss/Pos', loss_pos.item(), global_step)
                writer.add_scalar('Loss/Neg', loss_neg.item(), global_step)
            
            if i % 10 == 0:
                print(f"Epoch [{epoch}][{i}/{len(loader)}] Loss: {total_loss.item():.4f} "
                      f"(Pos: {loss_pos.item():.4f} | Neg: {loss_neg.item():.4f})")

        # ========================================================
        # End of Epoch Vis: Save GT & Prediction Overlay
        # ========================================================
        with torch.no_grad():
            # 取出当前 epoch 最后一次迭代的样本 (Batch Index 0)
            center_idx = opts.seq_len // 2
            center_frame = imgs_pos[0:1, :, center_idx, :, :] # [1, C, H, W]
            mask_gt = clean_rain_gt[0:1]             # [1, 1, H, W]
            mask_pred = pred_pos[0:1]                # [1, 1, H, W]
            
            def _save_vis(bg, mask, th, name):
                bg_img = utils.tensor2img(bg)
                mask_img = utils.tensor2img(mask)
                
                vis_overlay = bg_img.copy()
                if mask_img.ndim == 3:
                    is_rain = np.max(mask_img, axis=2) > th
                else:
                    is_rain = mask_img > th
                    
                vis_overlay[is_rain, 0] = 1.0 # Red
                vis_overlay[is_rain, 1] = 0.0
                vis_overlay[is_rain, 2] = 0.0
                
                # 保存到磁盘
                utils.save_img(vis_overlay, os.path.join(vis_dir, name))
                # 记录到 TensorBoard (需转换为 HWC RGB)
                writer.add_image(f'Vis/{name}', vis_overlay[:,:,::-1], epoch, dataformats='HWC')

            _save_vis(center_frame, mask_gt, 0, f"ep{epoch}_gt.png")
            _save_vis(center_frame, mask_pred, 0.08, f"ep{epoch}_pred.png")

        # 更新学习率并记录
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('LR', current_lr, epoch)
        print(f"Epoch {epoch} completed. Current LR: {current_lr:.6f}")
                
        # 保存模型
        if (epoch + 1) % 1 == 0:
            save_path = os.path.join(opts.save_dir, f"extractor_epoch_{epoch+1}.pth")
            torch.save(student_net.state_dict(), save_path)
            print(f"Model saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 路径配置
    parser.add_argument('--pos_dir', type=str, default=r'Train_data\5-RainExtract_data_stage2\positive\train')
    parser.add_argument('--neg_dir', type=str, default=r'Train_data\5-RainExtract_data_stage2\negative')
    parser.add_argument('--save_dir', type=str, default=r'Rain_extract_new\checkpoints\stage2')
    
    # 训练超参
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=50)
    
  
    parser.add_argument('--seq_len', type=int, default=3,
                    help='Video sequence length')

    parser.add_argument('--crop_size', type=int, default=256,
                    help='Random crop size')
    opts = parser.parse_args()

    # 补充参数
    opts.fp16 = False
    opts.rgb_max = 1.0
    
    if not os.path.exists(opts.save_dir):
        os.makedirs(opts.save_dir)
        
    train(opts)