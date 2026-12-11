"""半自动预标注: 阈值 → 形态学闭 → 最大轮廓 → boundingRect。

与阶段二 C++ 传统兜底同源算法 (spec §3.2)。
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

# 默认参数与 configs/preannotate.json 一致, 供测试直接用;
# 运行时一律从配置文件加载。
PREANNOTATE_DEFAULTS = {
    "binarize": {"mode": "otsu", "fixed_thresh": 127, "bright_product": True},
    "morph": {"close_kernel": 15, "iterations": 2},
    "size_filter": {"min_area_ratio": 0.005, "max_area_ratio": 0.95, "min_side_px": 64},
    "thumbnail_long_edge": 1600,
}


@dataclass
class SkipInfo:
    """预标注淘汰记录: 文件名 + 原因码 + 参考值。"""

    filename: str
    reason_code: str  # NO_CONTOUR / AREA_TOO_SMALL / AREA_TOO_LARGE / SIDE_TOO_SMALL
    detail: str = ""


def _binarize(gray: np.ndarray, params: dict) -> np.ndarray:
    """产品=255(白), 背景=0。"""
    mode = params["binarize"]["mode"]
    bright = params["binarize"]["bright_product"]
    if mode == "otsu":
        flag = cv.THRESH_BINARY | cv.THRESH_OTSU if bright else cv.THRESH_BINARY_INV | cv.THRESH_OTSU
        _, binary = cv.threshold(gray, 0, 255, flag)
    elif mode == "fixed":
        t = float(params["binarize"]["fixed_thresh"])
        flag = cv.THRESH_BINARY if bright else cv.THRESH_BINARY_INV
        _, binary = cv.threshold(gray, t, 255, flag)
    else:
        raise ValueError(f"未知二值化模式: {mode}")
    k = int(params["morph"]["close_kernel"])
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (k, k))
    return cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel, iterations=int(params["morph"]["iterations"]))


def _detect(gray: np.ndarray, params: dict) -> tuple[tuple[int, int, int, int] | None, str | None, str]:
    """跑完整检测链, 返回 (box, reason_code, detail)。

    box 非 None 时 reason_code 为 None; box 为 None 时 reason_code 必有值:
    NO_CONTOUR / AREA_TOO_SMALL / AREA_TOO_LARGE / SIDE_TOO_SMALL。
    """
    if gray.dtype != np.uint8:
        raise ValueError(f"输入必须是 uint8 灰度图, 实际 dtype={gray.dtype}")
    binary = _binarize(gray, params)
    contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, "NO_CONTOUR", ""
    biggest = max(contours, key=cv.contourArea)
    area = cv.contourArea(biggest)
    img_area = gray.shape[0] * gray.shape[1]
    ratio = area / img_area
    f = params["size_filter"]
    x, y, w, h = cv.boundingRect(biggest)
    if ratio < f["min_area_ratio"]:
        return None, "AREA_TOO_SMALL", f"area_ratio={ratio:.4f}"
    if ratio > f["max_area_ratio"]:
        return None, "AREA_TOO_LARGE", f"area_ratio={ratio:.4f}"
    if w < f["min_side_px"] or h < f["min_side_px"]:
        return None, "SIDE_TOO_SMALL", f"w={w},h={h}"
    return (x, y, w, h), None, ""


def find_product_bounding_box(gray: np.ndarray, params: dict) -> tuple[int, int, int, int] | None:
    """返回轴对齐框 (x, y, w, h) 或 None (无有效轮廓 / 尺寸过滤淘汰)。

    原因码经 _detect 可得; 注意: 均匀图 (如空传送带) Otsu 退化为阈值 0,
    全图变前景, 淘汰原因是 AREA_TOO_LARGE 而非 NO_CONTOUR。
    本模块与阶段二 C++ 兜底同源, C++ 端注意复刻此退化行为。

    另注: 无宽高比门禁 (冻结的 C++ RoiDetectConfig.max_aspect_ratio=10
    在此阶段不对等) — 预标注由人工快筛兜底, 阶段二再对齐。
    """
    box, _, _ = _detect(gray, params)
    return box
