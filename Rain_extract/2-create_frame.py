import os
import cv2


def resize_frame(
    frame,
    resize_short=None,
    resize_hw=None
):
    """
    对单帧进行 resize
    - resize_short: 指定短边大小（保持比例，推荐）
    - resize_hw: (h, w) 指定固定尺寸（不保持比例）
    """
    h, w = frame.shape[:2]

    if resize_short is not None:
        scale = resize_short / min(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        frame = cv2.resize(
            frame,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

    elif resize_hw is not None:
        new_h, new_w = resize_hw
        frame = cv2.resize(
            frame,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

    return frame


def extract_frames_from_videos(
    video_dir,
    output_dir,
    video_exts=(".mp4", ".avi", ".mov", ".mkv"),
    sample_interval=25,  # 例如 25：每 25 帧取 1 帧
    resize_short=None,     # 例如 512，按短边 resize（推荐）
    resize_hw=None         # 例如 (512, 512)，固定尺寸
):
    """
    遍历视频文件夹，将每个视频的所有帧导出到
    以视频名命名的子文件夹中，并支持 resize
    """

    if not isinstance(sample_interval, int) or sample_interval < 1:
        raise ValueError("sample_interval 必须是 >= 1 的整数")

    os.makedirs(output_dir, exist_ok=True)

    video_files = [
        f for f in os.listdir(video_dir)
        if f.lower().endswith(video_exts)
    ]

    for video_name in video_files:
        video_path = os.path.join(video_dir, video_name)
        video_stem = os.path.splitext(video_name)[0]

        video_out_dir = os.path.join(output_dir, video_stem)
        os.makedirs(video_out_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        read_idx = 0
        save_idx = 1

        if not cap.isOpened():
            print(f"无法打开视频: {video_path}")
            continue

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            read_idx += 1

            # === 采样间隔：每 sample_interval 帧保存 1 帧（1, 1+interval, ...） ===
            if (read_idx - 1) % sample_interval != 0:
                continue

            # === resize（如果指定） ===
            frame = resize_frame(
                frame,
                resize_short=resize_short,
                resize_hw=resize_hw
            )

            frame_name = f"{save_idx:05d}.jpg"
            frame_path = os.path.join(video_out_dir, frame_name)

            cv2.imwrite(frame_path, frame)
            save_idx += 1

        cap.release()
        print(f"{video_name} 导出完成，共 {save_idx - 1} 帧（采样间隔={sample_interval}）")


if __name__ == "__main__":
    video_dir = r"D:\0-Grade0\3-Geolocation\data"
    output_dir = r"D:\0-Grade0\3-Geolocation\data"

    extract_frames_from_videos(
        video_dir,
        output_dir,
        sample_interval=1, # 每 25 帧取 1 帧
        resize_short=None # 按短边 resize
        # resize_hw=(512, 512)
    )
