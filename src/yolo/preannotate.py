"""半自动预标注: 阈值 → 形态学闭 → 最大轮廓 → boundingRect。

与阶段二 C++ 传统兜底同源算法 (spec §3.2)。
"""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

# 默认参数与 configs/yolo/preannotate.json 一致, 供测试直接用;
# 运行时一律从配置文件加载。
PREANNOTATE_DEFAULTS = {
    "binarize": {"mode": "otsu", "fixed_thresh": 127, "bright_product": True},
    "morph": {"close_kernel": 15, "iterations": 2},
    "size_filter": {"min_area_ratio": 0.005, "max_area_ratio": 0.95, "min_side_px": 64},
    "thumbnail_long_edge": 1600,
}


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

    注: close(15x15, iter=2) 等效单次 close(29x29) (矩形核可复合); 前景触边时默认边界值使其保持焊接 — C++ 复刻需一致。
    """
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError(f"输入必须是 uint8 单通道灰度图, 实际 dtype={gray.dtype}, ndim={gray.ndim}")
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


def _to_yolo_line(box: tuple[int, int, int, int], img_w: int, img_h: int) -> str:
    """归一化 YOLO txt: `class cx cy w h` (class=0)。"""
    x, y, w, h = box
    return f"0 {(x + w / 2) / img_w:.6f} {(y + h / 2) / img_h:.6f} {w / img_w:.6f} {h / img_h:.6f}"


def _save_thumbnail(img: np.ndarray, box: tuple[int, int, int, int], out_path: Path, long_edge: int) -> None:
    """带框缩略图: 先缩后画, 避免 16K 全图拷贝; 灰度图上框为黑色描边。"""
    h, w = img.shape[:2]
    r = min(1.0, long_edge / max(h, w))
    if r < 1.0:
        vis = cv.resize(img, (int(w * r), int(h * r)), interpolation=cv.INTER_AREA)
    else:
        vis = img.copy()
    vh, vw = vis.shape[:2]
    x, y, bw, bh = box
    cv.rectangle(vis,
                 (int(x * r), int(y * r)),
                 (int((x + bw) * r), int((y + bh) * r)),
                 0,  # 灰度图: 黑色描边
                 max(2, min(vw, vh) // 400))
    cv.imwrite(str(out_path), vis)


def run_preannotate(images_dir: Path, labels_dir: Path, thumbs_dir: Path, skip_path: Path, params: dict) -> dict:
    """批量预标注。返回统计 {total, labeled, skipped}。

    淘汰图不写假标注, 记入 skip 报告 (原因码来自 _detect 单源)。
    """
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {images_dir}")
    labels_dir = Path(labels_dir)
    if labels_dir.exists() and any(labels_dir.glob("*.txt")):
        stale = sorted(p.name for p in labels_dir.glob("*.txt"))
        raise FileExistsError(
            f"labels 目录已有历史标注, 重跑会与本次结果混淆 (清理或换目录): {labels_dir}, 例如: {', '.join(stale[:3])}")
    thumbs_dir = Path(thumbs_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)
    skips: list[dict] = []
    labeled = 0
    seen_stems: set[str] = set()
    for i, p in enumerate(files, 1):
        print(f"preannotate: [{i}/{len(files)}] {p.name}")
        if p.stem in seen_stems:
            skips.append({"filename": p.name, "reason_code": "STEM_COLLISION",
                          "detail": f"stem={p.stem} 已处理"})
            continue
        seen_stems.add(p.stem)
        img = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
        if img is None:
            skips.append({"filename": p.name, "reason_code": "READ_FAILED", "detail": ""})
            continue
        try:
            box, reason, detail = _detect(img, params)
            if box is None:
                skips.append({"filename": p.name, "reason_code": reason, "detail": detail})
                continue
            (labels_dir / f"{p.stem}.txt").write_text(
                _to_yolo_line(box, img.shape[1], img.shape[0]) + "\n", encoding="utf-8")
            _save_thumbnail(img, box, thumbs_dir / f"{p.stem}.jpg", int(params["thumbnail_long_edge"]))
            labeled += 1
        except Exception as e:  # 单图失败不中断批量, 记入报告
            skips.append({"filename": p.name, "reason_code": "ERROR",
                          "detail": f"{type(e).__name__}: {e}"})
            continue

    skip_path = Path(skip_path)
    skip_path.parent.mkdir(parents=True, exist_ok=True)
    skip_path.write_text(json.dumps(skips, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = {"total": len(files), "labeled": labeled, "skipped": len(skips)}
    print(f"preannotate: total={stats['total']} labeled={stats['labeled']} skipped={stats['skipped']}")
    return stats
