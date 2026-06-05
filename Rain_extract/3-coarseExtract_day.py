from __future__ import annotations

import cv2
import torch
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class FastDeRainOptions:
    """Options aligned with the real-video FastDeRain example."""

    lam1: float = 1e-2
    lam2: float = 1e-3
    lam3: float = 1e-2
    lam4: float = 1e-2
    mu: float = 1.0
    maxit: int = 100
    tol: float = 1e-3
    debug: bool = False


@dataclass
class RainMaskFilterOptions:
    """Mask-based post-filter built on top of the raw FastDeRain output."""

    enabled: bool = True
    threshold_255: float = 10.0
    threshold_01: float = 0.05
    remove_from_both_frames: bool = False


def _select_rain_threshold(r_frame: np.ndarray, opts: RainMaskFilterOptions) -> float:
    r_max = float(np.max(r_frame)) if r_frame.size else 0.0
    return float(opts.threshold_01 if r_max <= 1.0 else opts.threshold_255)


def build_binary_rain_mask(r_frame: np.ndarray, opts: RainMaskFilterOptions) -> np.ndarray:
    """Build a binary rain mask using the same threshold logic as overlay/rain output."""

    threshold = _select_rain_threshold(r_frame, opts)
    return np.asarray(r_frame, dtype=np.float32) > threshold


def soft_threshold(x: torch.Tensor, tau: float) -> torch.Tensor:
    out = torch.abs(x) - tau
    out = torch.maximum(out, torch.zeros_like(out))
    out *= torch.sign(x)
    return out


def forward_dx(x: torch.Tensor) -> torch.Tensor:
    return torch.roll(x, shifts=-1, dims=0) - x


def forward_dy(x: torch.Tensor) -> torch.Tensor:
    return torch.roll(x, shifts=-1, dims=1) - x


def forward_dt(x: torch.Tensor) -> torch.Tensor:
    return torch.roll(x, shifts=-1, dims=2) - x


def forward_dx_t(x: torch.Tensor) -> torch.Tensor:
    return torch.roll(x, shifts=1, dims=0) - x


def forward_dy_t(x: torch.Tensor) -> torch.Tensor:
    return torch.roll(x, shifts=1, dims=1) - x


def forward_dt_t(x: torch.Tensor) -> torch.Tensor:
    return torch.roll(x, shifts=1, dims=2) - x


def _freq_response_sq(length: int, axis: int, device: torch.device, ndim: int = 3) -> torch.Tensor:
    omega = 2.0 * torch.pi * torch.arange(length, dtype=torch.float32, device=device) / float(length)
    response = 2.0 - 2.0 * torch.cos(omega)
    shape = [1] * ndim
    shape[axis] = length
    return response.view(shape)


def rgb_frames_to_y_video(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Convert RGB frames to the Y channel (H x W x T grayscale tensor)."""

    gray_frames = []
    for frame in frames:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Each frame must have shape (H, W, 3).")

        frame_255 = frame * 255.0 if np.max(frame) <= 1.0 else frame
        y = 0.299 * frame_255[:, :, 0] + 0.587 * frame_255[:, :, 1] + 0.114 * frame_255[:, :, 2]
        gray_frames.append(y.astype(np.float32))

    return np.stack(gray_frames, axis=2)


def fastderain_extract_r(video: np.ndarray, opts: FastDeRainOptions | None = None) -> np.ndarray:
    """Extract only the rain layer R using PyTorch for GPU acceleration."""

    opts = opts or FastDeRainOptions()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    max_value = float(np.max(video)) if video.size else 0.0
    scale = 255.0 if max_value > 1.0 else 1.0
    o_np = video / scale

    o = torch.from_numpy(o_np).to(device, dtype=torch.float32)
    height, width, frames = o.shape

    eigs_dx_t_dx = _freq_response_sq(height, axis=0, device=device)
    eigs_dy_t_dy = _freq_response_sq(width, axis=1, device=device)
    eigs_dt_t_dt = _freq_response_sq(frames, axis=2, device=device)

    r = torch.zeros_like(o)
    b = o.clone()
    d1 = torch.zeros_like(o)
    d2 = torch.zeros_like(o)
    d3 = torch.zeros_like(o)
    d4 = torch.zeros_like(o)

    demon_b = (1.0 + opts.mu * eigs_dy_t_dy + opts.mu * eigs_dt_t_dt).to(torch.complex64)
    demon_r = ((1.0 + opts.mu) + opts.mu * eigs_dx_t_dx).to(torch.complex64)
    norm_o = torch.norm(o) + 1e-12

    relcha = float("inf")
    iteration = 0

    while relcha > opts.tol and iteration < opts.maxit:
        r_prev = r.clone()
        b_prev = b.clone()

        nu1 = forward_dx(r) - d1
        v1 = soft_threshold(nu1, opts.lam1 / opts.mu)

        nu2 = r - d2
        v2 = soft_threshold(nu2, opts.lam2 / opts.mu)

        nu3 = forward_dy(b) - d3
        v3 = soft_threshold(nu3, opts.lam3 / opts.mu)

        nu4 = forward_dt(b) - d4
        v4 = soft_threshold(nu4, opts.lam4 / opts.mu)

        b_rhs = o - r + opts.mu * forward_dy_t(v3 + d3) + opts.mu * forward_dt_t(v4 + d4)
        b = torch.fft.ifftn(torch.fft.fftn(b_rhs) / demon_b).real
        b = torch.clamp(b, min=0.0)
        b = torch.minimum(b, o)

        r_rhs = o - b + opts.mu * forward_dx_t(v1 + d1) + opts.mu * (v2 + d2)
        r = torch.fft.ifftn(torch.fft.fftn(r_rhs) / demon_r).real
        r = torch.clamp(r, min=0.0)
        r = torch.minimum(r, o)

        relcha_r = torch.norm(r_prev - r) / norm_o
        relcha_b = torch.norm(b_prev - b) / norm_o
        relcha = (relcha_r + relcha_b).item()

        if opts.debug and iteration % 20 == 0:
            print(f"iter={iteration} relcha_r={relcha_r:.6f} relcha_b={relcha_b:.6f} relcha={relcha:.6f}")

        if relcha < opts.tol:
            break

        d1 = -nu1 + v1
        d2 = -nu2 + v2
        d3 = -nu3 + v3
        d4 = -nu4 + v4
        iteration += 1

    return (r * scale).cpu().numpy()


def build_rain_mask(r_raw: np.ndarray, opts: RainMaskFilterOptions) -> np.ndarray:
    """Build the final rain mask from the raw R via temporal and shape filtering."""

    threshold = _select_rain_threshold(r_raw, opts)
    mask = r_raw >= threshold
    if not opts.enabled or mask.ndim != 3:
        return mask

    mask = mask.copy()

    if mask.shape[2] >= 2:
        original_mask = mask.copy()
        for idx in range(1, mask.shape[2]):
            overlap_mask = original_mask[:, :, idx - 1] & original_mask[:, :, idx]
            if not np.any(overlap_mask):
                continue

            mask[:, :, idx][overlap_mask] = False
            if opts.remove_from_both_frames:
                mask[:, :, idx - 1][overlap_mask] = False

    # OpenCV kernel shape is (height, width). Here 1x2 / 1x3 mean horizontal kernels.
    erosion_kernel = np.ones((2, 2), dtype=np.uint8)
    dilation_kernel = np.ones((3, 1), dtype=np.uint8)

    filtered_mask = np.zeros_like(mask, dtype=bool)
    for idx in range(mask.shape[2]):
        frame_mask = mask[:, :, idx].astype(np.uint8)
        frame_mask = cv2.erode(frame_mask, erosion_kernel, iterations=1)
        #frame_mask = cv2.dilate(frame_mask, dilation_kernel, iterations=1)

        kept_mask = np.zeros_like(frame_mask)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(frame_mask, connectivity=8)
        for label_idx in range(1, num_labels):
            width = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            height = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            if height > 1.5 * width:
                kept_mask[labels == label_idx] = 1

        filtered_mask[:, :, idx] = kept_mask.astype(bool)

    return filtered_mask


def filter_rain_from_raw_r(
    r_raw: np.ndarray,
    opts: RainMaskFilterOptions | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a mask from raw R and apply it back to the original raw R."""

    opts = opts or RainMaskFilterOptions()
    final_mask = build_rain_mask(r_raw, opts)
    filtered_r = np.asarray(r_raw, dtype=np.float32) * final_mask.astype(np.float32)
    return filtered_r, final_mask


def make_red_overlay_frame(frame_bgr: np.ndarray, mask_2d: np.ndarray, overlay_strength: float = 1.0) -> np.ndarray:
    """Overlay rain mask onto the original BGR frame using pure red."""

    frame = np.asarray(frame_bgr, dtype=np.float32)
    mask = np.asarray(mask_2d, dtype=bool)

    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame_bgr must have shape (H, W, 3).")
    if mask.ndim != 2:
        raise ValueError("mask_2d must have shape (H, W).")

    overlay_strength = float(np.clip(overlay_strength, 0.0, 1.0))

    overlay = frame.copy()
    if np.any(mask):
        red = np.array([0.0, 0.0, 255.0], dtype=np.float32)
        overlay[mask] = overlay[mask] * (1.0 - overlay_strength) + red * overlay_strength

    return np.clip(overlay, 0.0, 255.0).astype(np.uint8)


def process_video_file_windowed(
    input_path: str | Path,
    rain_out: str | Path,
    overlay_out: str | Path,
    opts: FastDeRainOptions,
    filter_opts: RainMaskFilterOptions,
    output_fps: float | None = None,
    read_stride: int = 1,
    max_frames: int | None = None,
    window_frames: int = 16,
    overlap_frames: int = 4,
    overlay_strength: float = 1.0,
) -> None:
    if window_frames <= 0 or overlap_frames < 0 or overlap_frames >= window_frames:
        raise ValueError("Invalid window or overlap size.")
    if read_stride <= 0:
        raise ValueError("read_stride must be positive.")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if output_fps is None:
        if source_fps and source_fps > 0:
            output_fps = max(source_fps / float(read_stride), 1e-6)
        else:
            output_fps = 25.0

    frame_buffer = []
    read_count = 0
    eof = False
    first_window = True
    rain_writer = None
    overlay_writer = None

    def read_until(target_size: int) -> None:
        nonlocal eof, read_count, rain_writer, overlay_writer
        while len(frame_buffer) < target_size and not eof:
            if max_frames is not None and read_count >= max_frames:
                eof = True
                break

            ok, frame = cap.read()
            if not ok:
                eof = True
                break

            if rain_writer is None:
                height, width = frame.shape[:2]
                rain_writer = cv2.VideoWriter(
                    str(rain_out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    output_fps,
                    (width, height),
                    isColor=False,
                )
                overlay_writer = cv2.VideoWriter(
                    str(overlay_out),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    output_fps,
                    (width, height),
                    isColor=True,
                )

            frame_buffer.append(frame)
            read_count += 1

            for _ in range(read_stride - 1):
                if max_frames is not None and read_count >= max_frames:
                    eof = True
                    break
                if not cap.grab():
                    eof = True
                    break

    try:
        read_until(window_frames)
        if not frame_buffer:
            raise RuntimeError(f"No frames were read from: {input_path}")

        window_index = 0
        written_frames = 0

        while frame_buffer:
            rgb_frames = [frame[:, :, ::-1] for frame in frame_buffer]
            gray_video = rgb_frames_to_y_video(rgb_frames)

            r_raw = fastderain_extract_r(gray_video, opts)
            rain, rain_mask = filter_rain_from_raw_r(r_raw, filter_opts)

            if eof:
                start = 0 if first_window else overlap_frames
                end = rain.shape[2]
            else:
                start = 0 if first_window else overlap_frames
                end = rain.shape[2] - overlap_frames

            if end > start:
                for idx in range(start, end):
                    binary_mask = build_binary_rain_mask(rain[:, :, idx], filter_opts)
                    rain_frame = (binary_mask.astype(np.uint8) * 255)
                    rain_writer.write(rain_frame)

                    overlay_frame = make_red_overlay_frame(
                        frame_buffer[idx],
                        binary_mask,
                        overlay_strength=overlay_strength,
                    )
                    overlay_writer.write(overlay_frame)
                    written_frames += 1

            if opts.debug:
                mask_ratio = float(rain_mask.mean()) if rain_mask.size else 0.0
                print(
                    f"window={window_index} frames_in_window={rain.shape[2]} "
                    f"written_total={written_frames} mask_ratio={mask_ratio:.6f}"
                )

            if eof:
                break

            frame_buffer = frame_buffer[-overlap_frames:] if overlap_frames > 0 else []
            first_window = False
            window_index += 1
            read_until(window_frames)
    finally:
        cap.release()
        if rain_writer is not None:
            rain_writer.release()
        if overlay_writer is not None:
            overlay_writer.release()


def main() -> None:
    input_video = Path(r"Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰\test_1.mp4")
    output_rain = Path(r"Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰\test1_rain.mp4")
    output_overlay = Path(r"Train_data\1-铁塔数据\2-云南\数据-0602\度假区水务-滇池大酒店水体景观堰\test1_overlay.mp4")

    output_rain.parent.mkdir(parents=True, exist_ok=True)
    output_overlay.parent.mkdir(parents=True, exist_ok=True)

    opts = FastDeRainOptions(
        lam1=1e-2,
        lam2=1e-3,
        lam3=1e-3,
        lam4=1e-2,
        mu=1.0,
        maxit=75,
        tol=1e-3,
        debug=True,
    )
    filter_opts = RainMaskFilterOptions(
        enabled=True,
        threshold_255=6.0,
        threshold_01=0.05,
        remove_from_both_frames=False,
    )

    read_stride = 25
    output_fps = 1
    max_frames = 100
    window_frames = 14
    overlap_frames = 4
    overlay_strength = 1.0

    print(f"[*] Hardware Acceleration: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"[*] Processing Video: {input_video}")
    print(f"[*] Read Stride: {read_stride}")
    print(f"[*] Output FPS: {output_fps if output_fps is not None else 'auto'}")

    process_video_file_windowed(
        input_path=input_video,
        rain_out=output_rain,
        overlay_out=output_overlay,
        opts=opts,
        filter_opts=filter_opts,
        output_fps=output_fps,
        read_stride=read_stride,
        max_frames=max_frames,
        window_frames=window_frames,
        overlap_frames=overlap_frames,
        overlay_strength=overlay_strength,
    )
    print("[*] Processing Complete.")


if __name__ == "__main__":
    main()
