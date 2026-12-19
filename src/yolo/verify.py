"""Python 验证基准: 自研 Letterbox + ONNX 推理 + 坐标反算 → boxes.json。

letterbox_params / box_to_original 的公式是阶段二 C++ 端逐位对齐基准
(agent.md 红线 3.3: 误差 < 1px)。
"""

import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort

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
    """贪心 NMS, 返回保留索引 (按分数降序)。

    C++ 复刻: sorted 为稳定排序 → C++ 用 std::stable_sort 或 (score desc, index asc) 比较器,
    勿用 std::sort (不稳定); 抑制条件为 iou >= thresh (恰好等于阈值时抑制, 与 ultralytics 一致)。
    """
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return keep


def _preprocess(img: np.ndarray, target: int, fill: int) -> tuple[np.ndarray, tuple]:
    """原图 → (1,3,S,S) float32 归一化张量 + letterbox 参数。

    灰度单通道 → BGR 三通道 (C++ 端复刻: GRAY2BGR 等价复制通道)。
    契约: 先复制三通道再缩放 (replicate-then-resize) — 与训练管线一致。
    已实测 (2026-12, 真实 10000x7200 图): 先缩后复制 (resize-then-replicate) 与本顺序
    输出 bit-exact 相同 (张量差 0 LSB, 框差 0 像素), 但快 ~30x (0.5ms vs 15.5ms)。
    C++ 端可任选; 产线帧率敏感时用先缩后复制。
    """
    if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv.cvtColor(img, cv.COLOR_BGRA2BGR)
    elif img.ndim == 3 and img.shape[2] == 3:
        pass
    else:
        raise ValueError(f"不支持的图像形状: {img.shape}")
    h, w = img.shape[:2]
    r, new_w, new_h, pad_x, pad_y = letterbox_params(w, h, target)
    resized = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_LINEAR)
    canvas = np.full((target, target, 3), fill, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    chw = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw[None], (r, pad_x, pad_y, w, h)


def _postprocess(raw: np.ndarray, conf_thresh: float, nms_iou: float) -> tuple | None:
    """(1, 5, N) xywh+conf → 最高分框 (xyxy, conf) 或 None。

    C++ 复刻注意: 此处仅取最高分保留框; NMS 语义见 nms_single_class;
    conf 过滤为 >= conf_thresh (含等号, C++ 复刻一致)。
    """
    arr = raw[0]  # (5, N)
    xs, ys, ws, hs, confs = arr[0], arr[1], arr[2], arr[3], arr[4]
    mask = confs >= conf_thresh
    if not mask.any():
        return None
    xs, ys, ws, hs, confs = xs[mask], ys[mask], ws[mask], hs[mask], confs[mask]
    boxes = [(x - w / 2, y - h / 2, x - w / 2 + w, y - h / 2 + h)
             for x, y, w, h in zip(xs, ys, ws, hs)]
    keep = nms_single_class(boxes, list(confs), nms_iou)
    if not keep:
        return None
    best = keep[0]
    return boxes[best], float(confs[best])


def run_verify(onnx_path: str, images_dir: Path, out_json: Path, cfg: dict) -> dict:
    """批量推理 + 反算 → boxes.json。输出 {meta, results} 两级结构:

    meta: {onnx, imgsz, conf, nms_iou, letterbox_fill} — 溯源防陈旧基准误比对;
    results 每条: {filename, box:[x1,y1,x2,y2]|null, conf|None}。

    输出为阶段二 C++ 端对齐基准 (同图同框, 坐标差 < 1px)。
    """
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    target = int(cfg["imgsz"])
    conf = float(cfg["conf"])
    fill = int(cfg.get("letterbox_fill", LETTERBOX_FILL))
    nms_iou = float(cfg.get("nms_iou", 0.5))

    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {images_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)

    results = []
    t_all = []
    for p in files:
        img = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
        if img is None:
            results.append({"filename": p.name, "box": None, "conf": None})
            continue
        t0 = time.perf_counter()
        tensor, (r, pad_x, pad_y, w, h) = _preprocess(img, target, fill)
        raw = session.run(None, {input_name: tensor})[0]
        picked = _postprocess(raw, conf, nms_iou)
        if picked is None:
            results.append({"filename": p.name, "box": None, "conf": None})
        else:
            box_net, c = picked
            box = box_to_original(box_net, r, pad_x, pad_y, w, h)
            # float(v): 推理输出为 float32, round 后仍是 np.float32, json 不认, 须转原生 float
            results.append({"filename": p.name, "box": [round(float(v), 2) for v in box], "conf": round(c, 4)})
        t_all.append((time.perf_counter() - t0) * 1000.0)

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "onnx": str(onnx_path),
        "imgsz": target,
        "conf": conf,
        "nms_iou": nms_iou,
        "letterbox_fill": fill,
    }
    payload = {"meta": meta, "results": results}
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = {
        "total": len(files),
        "detected": sum(1 for x in results if x["box"] is not None),
        "failed": sum(1 for x in results if x["box"] is None),
        "mean_ms": round(float(np.mean(t_all)), 2) if t_all else 0.0,
        "max_ms": round(float(np.max(t_all)), 2) if t_all else 0.0,
    }
    print(f"verify: {stats}")
    return stats
