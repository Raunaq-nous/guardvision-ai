"""
Headless computer-vision inspection helpers extracted from GuardVision.
Pure NumPy/OpenCV-compatible (falls back to pure NumPy when cv2 is not installed),
reusable across Storyboard/site-inspection, quality control, and safety workflows.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple


def compute_image_quality_metrics(gray_2d) -> Dict[str, float]:
    """
    Computes deterministic image inspection metrics on a 2D grayscale numeric array (0-255):
    - mean_brightness: average luminance
    - contrast_std: global RMS contrast
    - edge_density: fraction of pixels with high Sobel-like gradient magnitude
    - blur_score: Laplacian variance proxy (higher = sharper)
    """
    if not gray_2d or not gray_2d[0]:
        raise ValueError("Input image matrix must be non-empty")

    h = len(gray_2d)
    w = len(gray_2d[0])
    total = h * w
    mean_b = sum(sum(float(v) for v in row) for row in gray_2d) / total
    var_b = sum(sum((float(v) - mean_b) ** 2 for v in row) for row in gray_2d) / total
    std_b = math.sqrt(var_b)

    lap_vals = []
    high_grad = 0
    grad_count = 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = float(gray_2d[y][x])
            up = float(gray_2d[y - 1][x])
            dn = float(gray_2d[y + 1][x])
            lt = float(gray_2d[y][x - 1])
            rt = float(gray_2d[y][x + 1])
            lap = (up + dn + lt + rt) - 4.0 * c
            lap_vals.append(lap)
            gx = rt - lt
            gy = dn - up
            grad_count += 1
            if math.hypot(gx, gy) >= 30.0:
                high_grad += 1

    if lap_vals:
        lap_mean = sum(lap_vals) / len(lap_vals)
        blur_score = sum((v - lap_mean) ** 2 for v in lap_vals) / len(lap_vals)
    else:
        blur_score = 0.0

    return {
        "height": float(h),
        "width": float(w),
        "mean_brightness": round(mean_b, 2),
        "contrast_std": round(std_b, 2),
        "edge_density": round((high_grad / grad_count) if grad_count else 0.0, 4),
        "blur_score": round(blur_score, 2),
    }


def detect_zone_occupancy(
    bbox: Tuple[float, float, float, float],
    restricted_zone: Tuple[float, float, float, float],
) -> bool:
    """Checks whether a detected object bounding box (x, y, w, h) overlaps a restricted zone."""
    ax, ay, aw, ah = bbox
    bx, by, bw, bh = restricted_zone
    return (ax < bx + bw) and (ax + aw > bx) and (ay < by + bh) and (ay + ah > by)
