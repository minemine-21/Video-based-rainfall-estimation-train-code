import os
import cv2
import numpy as np
import torch
import math
import time

# ------------------------- 工具函数-------------------------
def grad_x_2d(T: torch.Tensor) -> torch.Tensor:
    return torch.cat([T[:, 1:] - T[:, :-1], torch.zeros((T.shape[0], 1), device=T.device, dtype=T.dtype)], dim=1)

def grad_y_2d(T: torch.Tensor) -> torch.Tensor:
    return torch.cat([T[1:, :] - T[:-1, :], torch.zeros((1, T.shape[1]), device=T.device, dtype=T.dtype)], dim=0)

def div_x_2d(P: torch.Tensor) -> torch.Tensor:
    left = torch.zeros_like(P)
    left[:, :-1] = P[:, :-1] - P[:, 1:]
    left[:, -1] = P[:, -1]
    return left

def div_y_2d(P: torch.Tensor) -> torch.Tensor:
    top = torch.zeros_like(P)
    top[:-1, :] = P[:-1, :] - P[1:, :]
    top[-1, :] = P[-1, :]
    return top

def shrink(x: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.sign(x) * torch.clamp(torch.abs(x) - tau, min=0.0)

def bgr_to_y_tensor(frame_bgr: np.ndarray, device: str) -> torch.Tensor:
    """直接将单帧BGR转为Tensor放在GPU上，节省CPU内存"""
    ycbcr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycbcr[:, :, 0].astype(np.float32)
    return torch.from_numpy(y).to(device)

# ------------------------- 主算法-------------------------
def admm_per_frame(O_curr: torch.Tensor, O_prev: torch.Tensor, R_prev: torch.Tensor,
                   lambda1=100.0, lambda2=100.0, lambda3=60.0, lambda4=100.0,
                   beta=550.0, kmax=300, tol=1e-3):
    H, W = O_curr.shape
    device = O_curr.device

    R = torch.zeros_like(O_curr) 
    U = torch.zeros_like(O_curr)
    V = torch.zeros_like(O_curr)
    Wm = torch.zeros_like(O_curr)
    X = torch.zeros_like(O_curr)
    P1, P2, P3, P4 = [torch.zeros_like(O_curr) for _ in range(4)]
    
    beta1 = beta2 = beta3 = beta4 = beta

    wy = 2.0 * math.pi * torch.arange(0, H, device=device, dtype=torch.float32) / H
    wx = 2.0 * math.pi * torch.arange(0, W, device=device, dtype=torch.float32) / W
    Dy2 = (2.0 - 2.0 * torch.cos(wy)).unsqueeze(1)
    Dx2 = (2.0 - 2.0 * torch.cos(wx)).unsqueeze(0)
    denom = beta1 + beta2 * Dy2 + beta3 * Dx2 + beta4
    
    gradx_O_curr = grad_x_2d(O_curr)
    B_prev = O_prev - R_prev 

    for k in range(kmax):
        R_old = R
        U = shrink(R + P1 / beta1, lambda1 / beta1)
        V = shrink(grad_y_2d(R) + P2 / beta2, lambda2 / beta2)
        Wm = shrink(grad_x_2d(O_curr - R) + P3 / beta3, lambda3 / beta3)
        X = shrink((O_curr - R) - B_prev + P4 / beta4, lambda4 / beta4)
        
        term1 = beta1 * U - P1
        term2 = div_y_2d(beta2 * V - P2)
        term3 = div_x_2d(-beta3 * Wm + beta3 * gradx_O_curr + P3)
        term4 = -beta4 * X + beta4 * O_curr - beta4 * B_prev + P4
        b_rhs = term1 + term2 + term3 + term4
        
        b_hat = torch.fft.fft2(b_rhs)
        R_hat = b_hat / denom
        R = torch.fft.ifft2(R_hat).real
        
        R = torch.clamp(R, min=0.0)
        R = torch.minimum(R, O_curr)
        
        P1 = P1 + beta1 * (R - U)
        P2 = P2 + beta2 * (grad_y_2d(R) - V)
        P3 = P3 + beta3 * (grad_x_2d(O_curr - R) - Wm)
        P4 = P4 + beta4 * ((O_curr - R) - B_prev - X)
        
        rel_change = torch.norm(R - R_old) / (torch.norm(R_old) + 1e-8)
        if rel_change < tol:
            break
            
    return R

# ------------------------- 视频处理：优化为流式处理 -------------------------
# ------------------------- 视频处理：每15帧打印一次耗时 -------------------------
def process_video_sequential(input_path: str,
                             output_rain_path: str = 'rain_layer.mp4',
                             output_overlay_path: str = 'overlay_red.mp4',
                             skip_frames: int = 1,
                             scale_percent: float = None,
                             device: str = 'cuda',
                             params: dict = None,
                             binarize_thresh_abs: float = 0.0,
                             output_fps: float = None):
    
    # 1. 打开视频流
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened(): 
        raise RuntimeError(f"Cannot open video: {input_path}")
    
    total_frames_in_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    
    # 2. 读取第一帧以获取尺寸并初始化Writer
    ret, frame_0 = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Failed to read the first frame.")

    # 缩放处理
    if scale_percent is not None and 0 < scale_percent < 1:
        width = int(frame_0.shape[1] * scale_percent)
        height = int(frame_0.shape[0] * scale_percent)
        frame_0 = cv2.resize(frame_0, (width, height))
    else:
        height, width = frame_0.shape[:2]

    H, W = height, width
    print(f"Video Info: {total_frames_in_file} frames. Process Size: {W}x{H}. Original FPS: {fps}")

    # 3. 初始化 VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps_to_use = output_fps if output_fps is not None else (fps / skip_frames)
    
    #out_rain = cv2.VideoWriter(output_rain_path, fourcc, fps_to_use, (W, H), isColor=False)
    out_overlay = cv2.VideoWriter(output_overlay_path, fourcc, fps_to_use, (W, H), isColor=True)

    # 4. 初始化状态变量
    device_torch = 'cuda' if (device == 'cuda' and torch.cuda.is_available()) else 'cpu'
    
    O_prev = bgr_to_y_tensor(frame_0, device_torch)
    R_prev = torch.zeros_like(O_prev)

    # 写入第一帧的结果（R=0）
    #out_rain.write(np.zeros((H, W), dtype=np.uint8))
    out_overlay.write(frame_0)

    # --- 计时器初始化 ---
    processed_count = 1  # 已经处理了第0帧
    log_interval = 15    # 每多少帧打印一次
    
    interval_start_time = time.time() # 初始化这一轮的开始时间
    total_start_time = time.time()    # 总开始时间

    # 5. 循环读取后续帧
    frame_idx = 0 
    
    try:
        while True:
            # 读取下一帧
            ret, frame = cap.read()
            if not ret:
                break # 视频结束
            
            frame_idx += 1
            if frame_idx % skip_frames != 0:
                continue # 跳过该帧（skip_frames）

            # 缩放
            if scale_percent is not None and 0 < scale_percent < 1:
                frame = cv2.resize(frame, (width, height))

            # --- 核心处理 ---
            O_curr = bgr_to_y_tensor(frame, device_torch)
            
            # 运行 ADMM
            R_curr = admm_per_frame(O_curr, O_prev, R_prev, **params)
            
            # 更新历史变量
            R_prev = R_curr.detach()
            O_prev = O_curr 
            
            # --- 后处理与写入 ---
            Rf_np = R_curr.cpu().numpy()
            
            # 二值化和形态学
            R_bin_raw = (Rf_np > binarize_thresh_abs).astype(np.uint8) * 255
            kernel_open = np.ones((5, 5), np.uint8) 
            R_bin_opened = cv2.morphologyEx(R_bin_raw, cv2.MORPH_OPEN, kernel_open)
            kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
            R_bin_closed = cv2.morphologyEx(R_bin_opened, cv2.MORPH_CLOSE, kernel_close)
            R_bin = R_bin_closed 

            #out_rain.write(R_bin)

            # 叠加显示
            frame_overlay = frame.copy() 
            mask = R_bin.astype(bool)
            frame_overlay[mask, 2] = 255 
            frame_overlay[mask, 1] = 0
            frame_overlay[mask, 0] = 0
            out_overlay.write(frame_overlay)

            processed_count += 1
            
            # --- 打印进度 (核心修改点) ---
            if processed_count % log_interval == 0:
                now = time.time()
                cost_time = now - interval_start_time
                fps_batch = log_interval / cost_time
                
                # 计算预估剩余时间 (ETA)
                avg_time_per_frame = (now - total_start_time) / processed_count
                estimated_total_frames = total_frames_in_file / skip_frames
                remaining_frames = estimated_total_frames - processed_count
                eta_seconds = remaining_frames * avg_time_per_frame
                
                print(f"Processed {processed_count} frames. "
                      f"Last {log_interval} frames took: {cost_time:.2f}s "
                      f"({fps_batch:.2f} FPS). "
                      f"ETA: {eta_seconds/60:.1f} min")
                
                # 重置这一轮的开始时间
                interval_start_time = time.time()

    except Exception as e:
        print(f"\nError during processing loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 6. 资源释放
        cap.release()
        #out_rain.release()
        out_overlay.release()
        total_time = time.time() - total_start_time
        print(f"\nFinished. Processed {processed_count} frames in {total_time:.2f}s.")
        print(f"Outputs saved to: {output_rain_path}")

if __name__ == "__main__":
    INPUT_DIR = r"Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰"
    OUTPUT_DIR = r"Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰\output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    PARAMS_MODERATE_RAIN = {
        "lambda1": 100.0, "lambda2": 100.0, "lambda3": 60.0, "lambda4": 100.0,
        "beta": 550.0, "kmax": 300, "tol": 1e-3
    }

    VIDEO_EXTS = [".mp4", ".avi", ".mov", ".wmv", ".mkv"]

    # 批量处理目录下的视频文件
    for fname in os.listdir(INPUT_DIR):
        fpath = os.path.join(INPUT_DIR, fname)
        if not os.path.isfile(fpath):
            continue

        ext = os.path.splitext(fname)[1].lower()
        if ext not in VIDEO_EXTS:
            continue

        out_rain = os.path.join(OUTPUT_DIR, os.path.splitext(fname)[0] + "_rainlayer.mp4")
        out_overlay = os.path.join(OUTPUT_DIR, os.path.splitext(fname)[0] + "_overlay.mp4")

        print("--------------------------------------------------")
        print(f"开始处理: {fname}")

        try:
            process_video_sequential(
                input_path=fpath,
                output_rain_path=out_rain,
                output_overlay_path=out_overlay,
                skip_frames=25,
                scale_percent=0.5,
                device='cuda',
                params=PARAMS_MODERATE_RAIN,
                binarize_thresh_abs=0,
                output_fps=1
            )
        except Exception as e:
            print(f"处理失败 {fname}: {e}")

