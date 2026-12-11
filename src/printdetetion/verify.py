"""Python 验证基准: 自研 Letterbox + ONNX 推理 + 坐标反算 → boxes.json。

letterbox_params / box_to_original 的公式是阶段二 C++ 端逐位对齐基准
(agent.md 红线 3.3: 误差 < 1px)。
"""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

LETTERBOX_FILL = 114  # ultralytics 习惯补边灰度


def letterbox_params(width: int, height: int, target: int) -> tuple[float, int, int, int, int]:
    """等比缩放 + 对称补边。

    r = min(S/W, S/H); new = round(dim * r); pad = (S - new) // 2 (左/上)。
    返回 (r, new_w, new_h, pad_x, pad_y)。

    C++ 复刻红线 (agent.md 3.3, <1px):
    - round() 为银行家舍入 (x.5 → 偶数); 用 std::nearbyint (默认 FP 舍入模式), 勿用 std::round。
    - r = min(S/W, S/H) 必须用 double 计算; C++ int 相除会静默截断, 灾难性。
    - r 与框坐标全程 double; float 无法精确判定 x.5 tie。
    - 反算一律除以 r, 勿乘预计算 1/r (浮点结果不同)。
    - new <= S 恒成立 (W*r <= S 数学保证, FP 过冲 ~1e-13 远低于 0.5 舍入阈值),
      故 (S-new)//2 分子非负, C++ 整除 floor/trunc 无差别。
    - 无 ultralytics 的 max(new,1) 下限 (仅 aspect>=1280:1 可达, 线扫场景不出现);
      两端保持一致: 均不设下限。
    """
    r = min(target / width, target / height)
    new_w = int(round(width * r))
    new_h = int(round(height * r))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return r, new_w, new_h, pad_x, pad_y


def box_to_original(box: tuple[float, float, float, float], r: float, pad_x: int, pad_y: int,
                    width: int, height: int) -> tuple[float, float, float, float]:
    """letterbox 空间 (x1,y1,x2,y2) → 原图坐标, clamp 到 [0, W-1]/[0, H-1] (像素下标约定)。

    clamp 后可能出现 x2 == x1 (框整体越界) — 阶段二 C++ 须按 agent.md 3.4 校验
    x2 > x1 并触发兜底, 此处不报错。
    """
    x1 = (box[0] - pad_x) / r
    y1 = (box[1] - pad_y) / r
    x2 = (box[2] - pad_x) / r
    y2 = (box[3] - pad_y) / r
    x1 = min(max(x1, 0.0), width - 1.0)
    y1 = min(max(y1, 0.0), height - 1.0)
    x2 = min(max(x2, 0.0), width - 1.0)
    y2 = min(max(y2, 0.0), height - 1.0)
    return x1, y1, x2, y2


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def nms_single_class(boxes: list[tuple[float, float, float, float]], scores: list[float], iou_thresh: float) -> list[int]:
    """贪心 NMS, 返回保留索引 (按分数降序)。"""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return keep
