from pathlib import Path

import cv2
import numpy as np
import rawpy

def load_rgb_frame(load_path: Path, bit_depth: int) -> np.ndarray:

    _check_bit_depth(bit_depth)
    if not load_path.is_file():
        raise FileNotFoundError(
            f"Image file not found: '{load_path}'. Check that the path and filename are correct."
        )
    img_format = load_path.suffix.lower()

    if img_format == ".nef":
        with rawpy.imread(str(load_path)) as raw:
            rgb_frame = raw.postprocess(use_camera_wb=True, output_bps=bit_depth)
            if rgb_frame is None:
                raise FileNotFoundError(f"Failed to load image at '{load_path}'")

    elif img_format in [".jpg", ".jpeg", ".png"]:
        # cv2 reads in as bgr by default and needs switching to rgb
        read_flag = (
            cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR
            if bit_depth == 16
            else cv2.IMREAD_COLOR
        )
        bgr_frame = cv2.imread(str(load_path), read_flag)
        if bgr_frame is None:
            raise FileNotFoundError(f"Failed to load image at '{load_path}'")
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

    else:
        raise TypeError(f"Unsupported image format: '{img_format}'")

    return rgb_frame

def load_mono_frame(load_path: Path, bit_depth: int) -> np.ndarray:

    rgb_frame = load_rgb_frame(load_path, bit_depth)
    mono_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)

    return mono_frame

def _check_bit_depth(bit_depth: int, supported_bit_depth: list[int] | None = None) -> None:

    if supported_bit_depth is None:
        supported_bit_depth = [8,16]

    if bit_depth not in supported_bit_depth:
        raise ValueError(
            f"Unsupported bit depth: '{bit_depth}'. "
            f"Allowed bit depths are: {supported_bit_depth}"
        )

def get_binary_frame_from_mono(mono_frame: np.ndarray, binary_threshold: int, blur_radius: float, crop_factor: float) -> np.ndarray:

    if blur_radius < 0 or not (0 < crop_factor <= 1.0) or not (0 <= binary_threshold <= 255):
        raise ValueError(
            f"Invalid parameters provided to get_binary_frame_from_mono: "
            f"{blur_radius=}, {crop_factor=}, {binary_threshold=}. "
            f"Requirements: blur_radius >= 0, 0 < crop_factor <= 1.0, and 0 <= binary_threshold <= 255."
        )

    # Binary masks only supports 8-bit inputs
    bit_depth = mono_frame.dtype.itemsize * 8
    _check_bit_depth(bit_depth=bit_depth, supported_bit_depth=[8])

    # Threshold and blur the frame:
    _, binary_frame = cv2.threshold(
        mono_frame, binary_threshold, 255, cv2.THRESH_BINARY
    )
    if blur_radius > 0:
        # Blur kernel size must be odd
        ksize = int(2 * np.ceil(blur_radius) + 1)
        binary_frame = cv2.GaussianBlur(
            binary_frame, (ksize, ksize), sigmaX=blur_radius
        )
    _, binary_frame = cv2.threshold(
        binary_frame, 100, 255, cv2.THRESH_BINARY
    )

    # Calculate the pixels to be cropped:
    # Cropping is done to remove distortion effects on the edge of a frame from impacting the alignment process!
    if crop_factor < 1.0:
        height, width = binary_frame.shape[:2]
        margin_y = int((1.0 - crop_factor) * height / 2)
        margin_x = int((1.0 - crop_factor) * width / 2)
        binary_frame[:margin_y, :] = 0 # Top
        binary_frame[height - margin_y :, :] = 0 # Bottom
        binary_frame[margin_y : height - margin_y, :margin_x] = 0 # Left
        binary_frame[margin_y : height - margin_y, width - margin_x :] = 0 # Right

    return binary_frame
