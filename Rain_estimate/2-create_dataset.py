import os
import cv2
import torch
import pandas as pd
from datetime import datetime, timedelta
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
import sys
import re

"""
- 视频文件夹中的视频需包含时间戳，格式如 "YYYY-MMDD-HHMMSS"
- Excel 文件需包含 'Datetime' 列，格式为可解析的时间戳  
- 输出为单个 .pt 文件，包含 images, labels, time, event 四个键
- 只对图片进行 resize，不做归一化处理
"""

def create_dataset_final_check(video_folder, excel_path, output_path, frame_skip, image_size=(224, 224)):
    # --- 1. 检查磁盘空间 ---
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    if hasattr(os, 'statvfs'):
        st = os.statvfs(output_dir)
        free_space_gb = (st.f_bavail * st.f_frsize) / (1024**3)
        print(f"磁盘剩余空间: {free_space_gb:.2f} GB")
        if free_space_gb < 10:
            print("【严重警告】磁盘空间可能不足以保存 5GB+ 的文件！请立即清理空间！")

    # --- 2. 加载 Excel ---
    print(f"正在加载 Excel: {excel_path}")
    rainfall_df = pd.read_excel(excel_path)
    rainfall_df['Datetime'] = pd.to_datetime(rainfall_df['Datetime'])
    rainfall_df.set_index('Datetime', inplace=True)

    # --- 3. 第一遍扫描：筛选有效数据并计算总数 ---
    print("正在扫描视频计算有效帧数...")
    video_files = [f for f in os.listdir(video_folder) if f.endswith('.mp4')]
    
    valid_tasks = [] # 存储待处理的任务元数据
    
    for video_filename in tqdm(video_files, desc="扫描元数据"):
        video_path = os.path.join(video_folder, video_filename)
        try:
            fname = os.path.splitext(video_filename)[0]
            # 仅当文件名中包含 "YYYY-MMDD-HHMMSS" 子串时进行匹配
            m = re.search(r"\d{4}-\d{4}-\d{6}", fname)
            if not m:
                # 未匹配到时间子串，跳过该文件
                continue
            time_str = m.group(0)
            start_time = datetime.strptime(time_str, '%Y-%m%d-%H%M%S')
        except Exception:
            # 解析失败时跳过该文件
            continue
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): continue
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        if fps == 0: continue

        # 仅筛选 Excel 中存在的时间点
        indices = range(0, total_frames, frame_skip)
        for idx in indices:
            ts = (start_time + timedelta(seconds=idx/fps)).replace(microsecond=0)
            if ts in rainfall_df.index:
                valid_tasks.append({
                    'path': video_path,
                    'frame_idx': idx,
                    'time': ts,
                    'intensity': rainfall_df.loc[ts, 'intensity'],
                    'event': rainfall_df.loc[ts, 'Event']
                })

    total_count = len(valid_tasks)
    print(f"\n>>> 最终有效数据量: {total_count} 张")
    if total_count == 0:
        print("错误：未找到任何匹配数据，程序退出。")
        return

    # --- 4. 预分配内存 (关键步骤，防崩溃) ---
    print(f"正在预分配内存 Tensor: shape=({total_count}, 3, {image_size[0]}, {image_size[1]})")
    # 直接在内存中开辟连续空间
    images_tensor = torch.zeros((total_count, 3, image_size[0], image_size[1]), dtype=torch.float32)
    labels_tensor = torch.zeros(total_count, dtype=torch.float32)
    
    # 列表预分配 (避免 append 造成的内存碎片)
    all_times = [None] * total_count
    all_events = [None] * total_count

    # 预处理函数
    # 只做resize，不做归一化
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ])

    # --- 5. 第二遍：读取并填充 ---
    # 按路径排序，减少视频文件的打开关闭次数
    valid_tasks.sort(key=lambda x: x['path'])
    
    current_video_path = ""
    cap = None
    
    print("开始读取并填充数据...")
    for i, task in enumerate(tqdm(valid_tasks, desc="处理进度")):
        v_path = task['path']
        f_idx = task['frame_idx']
        
        # 智能切换视频文件
        if v_path != current_video_path:
            if cap: cap.release()
            cap = cv2.VideoCapture(v_path)
            current_video_path = v_path
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"警告: 无法读取帧 {f_idx} from {v_path}")
            continue
            
        # 图片处理
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        img_t = transform(pil_img) # (3, 224, 224) float32
        
        # --- 填入预分配的位置 ---
        images_tensor[i] = img_t
        labels_tensor[i] = float(task['intensity'])
        
        # 填入列表
        all_times[i] = task['time']
        all_events[i] = task['event']

    if cap: cap.release()

 # --- 6. 构建字典并保存 ---
    print(f"\n数据填充完毕。正在构建字典...")
    
    dataset_dict = {
        'images': images_tensor,
        'labels': labels_tensor,
        'time': all_times,
        'event': all_events
    }

    try:
        print(f"正在写入硬盘: {output_path} (模式: Legacy/非ZIP)...")
        torch.save(dataset_dict, output_path, _use_new_zipfile_serialization=False)
        if hasattr(os, 'sync'):
            os.sync() 
            
        print(">>> 保存调用完成，已强制刷新缓冲区。")
        
        # 打印文件实际大小进行验证
        file_size_gb = os.path.getsize(output_path) / (1024**3)
        print(f">>> 实际文件大小: {file_size_gb:.2f} GB")
        
    except Exception as e:
        print(f"!!! 保存失败 !!! 错误信息: {e}")
        return

    # --- 7. 最终完整性自检---
    print("\n" + "="*30)
    print("      正在进行文件自检      ")
    print("="*30)
    try:
        check_data = torch.load(output_path, map_location='cpu', weights_only=False) 
        
        keys = list(check_data.keys())
        print(f"文件包含的键: {keys}")
        
        # 验证键名
        required_keys = ['images', 'labels', 'time', 'event']
        missing = [k for k in required_keys if k not in keys]
        
        if not missing:
            print("键名检查通过：包含所有必须的四个键。")
        else:
            print(f"键名检查失败！缺少: {missing}")

        # 验证数据量
        saved_count = len(check_data['labels'])
        print(f"保存的数据条数: {saved_count}")
        
        if saved_count == total_count:
            print(f"数据完整性检查通过：计划 {total_count} 条，实存 {saved_count} 条。")
        else:
            print(f"数据完整性警告：计划 {total_count} 条，但文件中只有 {saved_count} 条！")
            
        del check_data
        
    except Exception as e:
        print(f"文件依然无法读取！错误: {e}")
        print("建议：请检查你的磁盘格式是否为 FAT32（限制单文件 4GB），或者尝试分块保存。")

if __name__ == '__main__':
    VIDEO_FOLDER = r"Train_data\2-RainExtract_output\JOH\Rain_frame"
    #VIDEO_FOLDER = r"Train_data\2-RainExtract_output\JOH\Rain_mask"
    #VIDEO_FOLDER = r"Train_data\2-RainExtract_output\WRR23night\Rain_enhanced"

    EXCEL_PATH = r'Train_data\3-Rain_gauge_new\JOH雨量计_校正插值后.xlsx'
    
    OUTPUT_PATH = r"Train_data\0-Processed_data\JOH_day_frame.pt"
    #OUTPUT_PATH = r"Train_data\0-Processed_data\JOH_day_mask.pt"
    # OUTPUT_PATH = r"Train_data\0-Processed_data\WRR23_night.pt"
    create_dataset_final_check(VIDEO_FOLDER, EXCEL_PATH, OUTPUT_PATH, frame_skip=1)
