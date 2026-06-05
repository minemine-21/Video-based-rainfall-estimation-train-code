import cv2
import os
import shutil
import subprocess
import imageio


def _is_h264_codec(codec):
    """检查是否为 H264 相关的编码格式"""
    codec_norm = str(codec or "").strip().lower().replace(".", "")
    return codec_norm in {"h264", "avc1", "x264"}


def _validate_output_video(output_video_path, expected_size):
    """验证生成的视频文件是否有效以及分辨率是否正确"""
    if not os.path.exists(output_video_path):
        raise RuntimeError(f"输出视频文件不存在: {output_video_path}")

    if os.path.getsize(output_video_path) < 1024:
        raise RuntimeError("输出文件过小，视频写入可能失败。")

    cap = cv2.VideoCapture(output_video_path)
    if not cap.isOpened():
        raise RuntimeError("无法重新打开输出文件进行读取验证。")

    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        raise RuntimeError("无法从输出视频中读取第一帧。")

    h, w = frame.shape[:2]
    cap.release()

    exp_w, exp_h = expected_size
    if (w, h) != (exp_w, exp_h):
        raise RuntimeError(f"视频分辨率不匹配。实际: {(w, h)}, 预期: {(exp_w, exp_h)}")


def _probe_h264_with_ffprobe(output_video_path):
    """使用 ffprobe 验证视频实际编码是否为 H.264"""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError(
            "未找到 ffprobe，无法执行 H.264 深度验证。\n"
            "请安装 FFmpeg/ffprobe 或关闭 verify_h264 选项。"
        )

    cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,codec_tag_string",
        "-of", "default=nw=1:nk=0",
        output_video_path,
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 执行失败: {proc.stderr.strip() or proc.stdout.strip()}")

    codec_name = None
    codec_tag = None
    for line in (proc.stdout or "").splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k == "codec_name":
            codec_name = v
        elif k == "codec_tag_string":
            codec_tag = v

    if not codec_name:
        raise RuntimeError("ffprobe 未能返回 codec_name。")

    return codec_name, codec_tag


def _parse_time_to_seconds(t):
    """将数字或 'hh:mm:ss' / 'mm:ss' 格式的时间字符串转换为秒数"""
    if t is None:
        raise ValueError("时间参数不能为 None。")

    if isinstance(t, (int, float)):
        return float(t)

    s = str(t).strip()
    if not s:
        raise ValueError("时间参数不能为空字符串。")

    # 尝试直接转换为 float
    try:
        return float(s)
    except ValueError:
        pass

    parts = s.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"时间格式错误: '{t}'。预期格式为 hh:mm:ss 或 mm:ss")

    try:
        if len(parts) == 2:
            hh = 0
            mm = int(parts[0])
            ss = float(parts[1])
        else:
            hh = int(parts[0])
            mm = int(parts[1])
            ss = float(parts[2])
    except ValueError:
        raise ValueError(f"时间字符串包含无效的数字: '{t}'")

    if hh < 0 or mm < 0 or ss < 0:
        raise ValueError(f"时间数值不能为负数: '{t}'")
    if mm >= 60 or ss >= 60:
        raise ValueError(f"分钟或秒数不能大于等于 60: '{t}'")

    return hh * 3600.0 + mm * 60.0 + ss


def crop_video(
    input_video_path,
    output_video_path,
    start_time, 
    end_time,
    x, y, w, h,
    verify_h264=False
):
    """使用 OpenCV 读取并裁剪，使用 imageio 强行写入 H.264（绕过 OpenCV 自身的 DLL 依赖）"""
    
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开输入视频: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 0:
        fps = 25.0

    # 自动解析传入的时间字符串为秒数数
    start_sec = _parse_time_to_seconds(start_time)
    if end_time is None:
        end_sec = (total_frames / fps) if total_frames and total_frames > 0 else None
    else:
        end_sec = _parse_time_to_seconds(end_time)

    if end_sec is not None and end_sec < start_sec:
        raise ValueError(f"结束时间必须大于等于开始时间: start={start_time}, end={end_time}")

    start_frame = int(start_sec * fps)
    end_frame = int(end_sec * fps) if end_sec is not None else None

    # 帧范围安全限制
    start_frame = max(0, start_frame)
    if end_frame is not None and total_frames and total_frames > 0:
        end_frame = min(total_frames - 1, end_frame)

    # 自动创建输出文件夹
    out_dir = os.path.dirname(os.path.abspath(output_video_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # 利用 imageio 调用内置 ffmpeg 核心，强行设定编码器为 libx264
    writer = imageio.get_writer(
        output_video_path, 
        fps=fps, 
        codec='libx264', 
        macro_block_size=None
    )

    # 定位至起始帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_idx = start_frame

    print("开始裁剪并稳定写入纯正 H.264 视频...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if end_frame is not None and frame_idx > end_frame:
            break

        # 1. 裁剪感兴趣区域 (ROI)
        cropped = frame[y:y + h, x:x + w]

        if cropped.shape[0] != h or cropped.shape[1] != w:
            raise ValueError("裁剪区域超出了原视频的分辨率边界。")

        # 2. 颜色通道转换：OpenCV 默认 [BGR]，Imageio 必须接收 [RGB]
        cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

        # 3. 稳定写入 H264 数据帧
        writer.append_data(cropped_rgb)
        
        frame_idx += 1

    cap.release()
    writer.close()

    # 4. 文件完整性及长宽验证
    _validate_output_video(output_video_path, (w, h))

    # 如果有硬性深度校验需求，可开启 ffprobe 验证
    if verify_h264:
        codec_name, codec_tag = _probe_h264_with_ffprobe(output_video_path)
        if codec_name.lower() != "h264":
            raise RuntimeError(f"输出非 H.264 编码: {codec_name}")
        print(f"ffprobe 深度验证编码成功: {codec_name} ({codec_tag})")

    print("视频裁剪完成，已成功存为 H.264 编码的 MP4:", output_video_path)


if __name__ == "__main__":
    input_video = r"Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰\530112530000000031180000047_20260521033000_053000_1779603595_1\1779603595.mp4"
    output_video = r"Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰\test_2.mp4"

    # 支持标准的 hh:mm:ss 格式字符串
    start_time = "00:00:00"  
    end_time = "00:00:30"  

    # 裁剪分辨率范围
    x = 0     
    y = 0     
    w = 1920  
    h = 1080  

    crop_video(
        input_video_path=input_video, 
        output_video_path=output_video, 
        start_time=start_time, 
        end_time=end_time, 
        x=x, y=y, w=w, h=h,
        verify_h264=False # 若本地装了 ffprobe 可设为 True 
    )

  