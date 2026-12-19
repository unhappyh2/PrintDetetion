"""验证集批量推理: 全 val 图 infer 一遍, 与人工标注逐图对 IoU/四边偏差。

用法 (4070):
    uv run python scripts/yolo/infer_val.py \
        --weights models/yolo/train-8/weights/best.pt \
        --images datasets/split/images/val \
        --labels datasets/split/labels/val \
        --out outputs/yolo/val_report
    # 收紧 A/B: 同一命令再加 --snap-inset 跑到另一个 --out, 对比两份 report.json 的
    # summary (基线看 overshoot_imgs 越界张数; snap 后应为 0, inset_mean_px 应在边长的 ~0.1-0.3%)

产物 (out 目录):
    report.json          全量逐图结果 + 汇总 (IoU, 四边偏差, 越界/内切统计, 漏检)
    vis/<图名>.jpg       每张图的可视化 (红=最终框, 绿=人工; snap 开启时蓝=CNN 原框), 长边缩到 1600

判定口径与 scripts/yolo/infer_one.py 一致: 取最高 conf 框, clamp 到图像边界。
--snap-inset: 逐边在 CNN 框 ±band 窄条上做 1D 亮度剖面 (暗皮带↔亮产品), 吸附真实产品
边缘后向内让 safety_px; 找不到边缘的边保守内缩兜底 — 设计目标: 最终框绝不越出产品。
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def _gt_box(label_path: Path, w: int, h: int) -> list[float] | None:
    """YOLO txt (0 cx cy w h, 归一化) → 原图像素 xyxy。缺文件/空文件返回 None。"""
    if not label_path.is_file():
        return None
    lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None
    x1 = y1 = x2 = y2 = None
    for ln in lines:  # 多框取并集 (本数据集单框, 兼容未来多框)
        _, cx, cy, bw, bh = ln.split()
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        bx1, by1, bx2, by2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        x1 = bx1 if x1 is None else min(x1, bx1)
        y1 = by1 if y1 is None else min(y1, by1)
        x2 = bx2 if x2 is None else max(x2, bx2)
        y2 = by2 if y2 is None else max(y2, by2)
    return [x1, y1, x2, y2]


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


_SMOOTH = 9  # 剖面平滑窗 (px); safety_px 应 ≥ _SMOOTH/2, 覆盖过渡带残余


def _profile_edge(prof: np.ndarray, rising: bool, min_contrast: float) -> int | None:
    """1D 亮度剖面里找 暗↔亮 过渡中心。rising=True: 暗→亮 (产品的左/上边)。

    先盒式平滑抑制噪点, 取最大阶梯处, 再用过渡两侧电平差做对比度门限
    (列/行均值已把产品内部印刷纹理大幅平均掉, 残余幅度低于门限即判无边缘)。
    返回过渡中心在 prof 里的 index; 数据/对比度不足返回 None。
    """
    if prof.size < 4 * _SMOOTH + 2:
        return None
    s = np.convolve(prof, np.ones(_SMOOTH) / _SMOOTH, mode="valid")
    d = s[1:] - s[:-1] if rising else s[:-1] - s[1:]
    e = int(np.argmax(d)) + _SMOOTH // 2  # 近似过渡中心 (原剖面坐标)
    lo = prof[max(0, e - 2 * _SMOOTH):max(1, e - _SMOOTH)]
    hi = prof[e + _SMOOTH:e + 2 * _SMOOTH]
    if lo.size == 0 or hi.size == 0:
        return None
    amp = float(hi.mean() - lo.mean()) if rising else float(lo.mean() - hi.mean())
    return e if amp >= min_contrast else None


def _snap_inset(img, box, band_ratio: float, safety_px: float,
                min_contrast: float, fallback_ratio: float):
    """CNN 框逐边吸附产品真实边缘并内收 — 设计目标: 最终框绝不越出产品。

    场景先验: 暗皮带 + 亮产品。每边独立处理, 三种结局:
      snap      在 CNN 边 ±band 的窄条 (沿边取中间 80%, 避开四角) 上找 暗↔亮 过渡,
                吸附到过渡中心再向内让 safety_px — 跟着图像证据走的几何保证
      fallback  窄条可用但对比度不足 → 该边按 fallback_ratio × 盒长保守内缩 (统计兜底)
      none      窄条落在图外 (产品贴图边) → 保持 CNN 值
    返回 (新框 xyxy, 每边模式, 每边位移 new-old)。
    """
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1

    def col_profile(xa, xb, ya, yb):
        """竖直边: 每列灰度均值剖面 + 条带列原点。不可用返回 (None, 0)。"""
        xa, xb = max(0, int(round(xa))), min(W, int(round(xb)))
        ya, yb = max(0, int(round(ya))), min(H, int(round(yb)))
        if xb - xa < 4 * _SMOOTH + 2 or yb - ya < 16:
            return None, 0
        g = cv.cvtColor(img[ya:yb, xa:xb], cv.COLOR_BGR2GRAY)
        return g.mean(axis=0), xa

    def row_profile(xa, xb, ya, yb):
        """水平边: 每行灰度均值剖面 + 条带行原点。不可用返回 (None, 0)。"""
        xa, xb = max(0, int(round(xa))), min(W, int(round(xb)))
        ya, yb = max(0, int(round(ya))), min(H, int(round(yb)))
        if yb - ya < 4 * _SMOOTH + 2 or xb - xa < 16:
            return None, 0
        g = cv.cvtColor(img[ya:yb, xa:xb], cv.COLOR_BGR2GRAY)
        return g.mean(axis=1), ya

    my0, my1 = y1 + 0.1 * bh, y2 - 0.1 * bh  # 垂直边的取样行范围 (中间 80%)
    mx0, mx1 = x1 + 0.1 * bw, x2 - 0.1 * bw  # 水平边的取样列范围
    band_x, band_y = band_ratio * W, band_ratio * H
    new = [x1, y1, x2, y2]
    modes, moves = [], []

    def fix(idx, prof_origin, rising, sign, fb):
        """sign=+1: 内侧在增大方向 (x1/y1); -1: 内侧在减小方向 (x2/y2)。"""
        prof, origin = prof_origin
        old = new[idx]
        e = _profile_edge(prof, rising, min_contrast) if prof is not None else None
        if e is not None:
            v = origin + e + sign * safety_px  # 吸附到过渡中心, 再向内让 (x1/y1 向 +, x2/y2 向 -)
            modes.append("snap")
        elif prof is not None:
            v = old + sign * fb  # 有窄条但没找到边 → 保守内缩
            modes.append("fallback")
        else:
            v = old  # 窄条在图外
            modes.append("none")
        new[idx] = v
        moves.append(round(v - old, 1))

    fix(0, col_profile(x1 - band_x, x1 + band_x, my0, my1), True, 1, fallback_ratio * bw)
    fix(1, row_profile(mx0, mx1, y1 - band_y, y1 + band_y), True, 1, fallback_ratio * bh)
    fix(2, col_profile(x2 - band_x, x2 + band_x, my0, my1), False, -1, fallback_ratio * bw)
    fix(3, row_profile(mx0, mx1, y2 - band_y, y2 + band_y), False, -1, fallback_ratio * bh)

    # 退化保护: 吸附到产品内部图样导致盒子异常小 → 整体退回 CNN 框保守内缩
    if (new[2] - new[0]) < 0.5 * bw or (new[3] - new[1]) < 0.5 * bh:
        new = [x1 + fallback_ratio * bw, y1 + fallback_ratio * bh,
               x2 - fallback_ratio * bw, y2 - fallback_ratio * bh]
        modes, moves = ["fallback"] * 4, [round(new[i] - box[i], 1) for i in range(4)]
    new[0], new[2] = min(max(new[0], 0.0), W - 1), min(max(new[2], 0.0), W - 1)
    new[1], new[3] = min(max(new[1], 0.0), H - 1), min(max(new[3], 0.0), H - 1)
    if new[0] >= new[2] or new[1] >= new[3]:  # 兜底再兜底: 全失效回 CNN 框
        return list(box), ["none"] * 4, [0.0] * 4
    return new, modes, moves


def main() -> int:
    parser = argparse.ArgumentParser(description="验证集批量推理 + 对标注评估")
    parser.add_argument("--images", default="datasets/split/images/val", help="验证图目录")
    parser.add_argument("--labels", default="datasets/split/labels/val", help="验证标注目录")
    parser.add_argument("--weights", required=True, help="训练权重 (.pt)")
    parser.add_argument("--out", default="outputs/yolo/val_report", help="报告输出目录")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=2048, help="网络输入边长 (须与训练一致)")
    parser.add_argument("--no-vis", action="store_true", help="不存可视化图 (默认全存)")
    g = parser.add_argument_group("edge-snap 收紧 (A/B 实验, 默认关)")
    g.add_argument("--snap-inset", action="store_true",
                   help="逐边吸附产品真实边缘 + 内收 (设计目标: 框绝不越出产品)")
    g.add_argument("--band-ratio", type=float, default=0.01,
                   help="每边搜索带宽 (×该轴图像尺寸, 960 模型误差 ~1%% 覆盖)")
    g.add_argument("--safety-px", type=float, default=10,
                   help="吸附后向内让出的像素 (须 ≥ 平滑窗一半 ≈ 5)")
    g.add_argument("--min-contrast", type=float, default=25.0,
                   help="边缘电平差门限 (灰度级), 低于判无边缘走兜底")
    g.add_argument("--fallback-ratio", type=float, default=0.01,
                   help="找不到边缘时该边保守内缩比例 (×盒长)")
    args = parser.parse_args()

    images_dir, labels_dir = Path(args.images), Path(args.labels)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {images_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)
    if not files:
        raise FileNotFoundError(f"目录内无图像: {images_dir}")

    from ultralytics import YOLO
    model = YOLO(args.weights)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "vis"
    if not args.no_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, p in enumerate(files, 1):
        print(f"infer_val: [{i}/{len(files)}] {p.name}", flush=True)
        h, w = None, None
        pred = None
        conf = None
        # 与 infer_one 同口径: 彩色读入 (原图大, 只解码一次)
        img = cv.imread(str(p))
        if img is not None:
            h, w = img.shape[:2]
            results = model.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False)
            det = getattr(results[0], "boxes", None)
            if det is not None and len(det) > 0:
                k = int(np.argmax(det.conf.tolist()))
                x1, y1, x2, y2 = (float(v) for v in det.xyxy[k].tolist())
                pred = [min(max(x1, 0.0), w - 1), min(max(y1, 0.0), h - 1),
                        min(max(x2, 0.0), w - 1), min(max(y2, 0.0), h - 1)]
                conf = round(float(det.conf[k]), 4)

        pred_cnn = list(pred) if pred else None
        snap_modes = snap_moves = None
        if args.snap_inset and pred is not None:
            pred, snap_modes, snap_moves = _snap_inset(
                img, pred, args.band_ratio, args.safety_px,
                args.min_contrast, args.fallback_ratio)

        gt = _gt_box(labels_dir / f"{p.stem}.txt", w, h) if w else None
        row = {"filename": p.name, "width": w, "height": h,
               "pred": [round(v, 1) for v in pred] if pred else None,
               "pred_cnn": [round(v, 1) for v in pred_cnn] if pred_cnn else None,
               "snap_modes": snap_modes, "snap_moves": snap_moves,
               "conf": conf, "gt": gt,
               "iou": round(_iou(pred, gt), 4) if pred and gt else None,
               "delta": ([round(pred[j] - gt[j]) for j in range(4)]
                         if pred and gt else None)}  # x1,y1,x2,y2: 正=偏右/下或外扩
        if row["pred"] is None and img is None:
            row["note"] = "READ_FAILED"
        rows.append(row)

        # 同一遍画可视化 (避免大图二次解码): 红=最终框, 绿=人工, snap 时蓝=CNN 原框
        if not args.no_vis and img is not None:
            vis = img.copy()
            t = max(3, w // 500)
            if gt:
                gx1, gy1, gx2, gy2 = (int(round(v)) for v in gt)
                cv.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 255, 0), t)
            if snap_modes is not None and pred_cnn is not None:
                bx1, by1, bx2, by2 = (int(round(v)) for v in pred_cnn)
                cv.rectangle(vis, (bx1, by1), (bx2, by2), (255, 160, 0), max(2, t - 1))
            if pred:
                px1, py1, px2, py2 = (int(round(v)) for v in pred)
                cv.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), t)
                tag = f'IoU={row["iou"] if row["iou"] is not None else "n/a"} conf={conf}'
                if snap_modes is not None:
                    tag += f' snap={snap_modes.count("snap")}/4'
            else:
                tag = "NO DETECTION"
            cv.putText(vis, tag, (50, 100), cv.FONT_HERSHEY_SIMPLEX,
                       max(1.5, w / 1200), (0, 0, 255), max(2, t // 2), cv.LINE_AA)
            s = 1600 / max(h, w)
            if s < 1.0:
                vis = cv.resize(vis, (int(w * s), int(h * s)), interpolation=cv.INTER_AREA)
            cv.imwrite(str(vis_dir / f"{p.stem}.jpg"), vis)

    ious = [r["iou"] for r in rows if r["iou"] is not None]
    detected = sum(1 for r in rows if r["pred"] is not None)
    deltas = np.array([r["delta"] for r in rows if r["delta"] is not None], dtype=float) \
        if any(r["delta"] for r in rows) else None
    summary = {
        "total": len(rows),
        "detected": detected,
        "missed": len(rows) - detected,
        "gt_missing": sum(1 for r in rows if r["gt"] is None),
        "iou_mean": round(float(np.mean(ious)), 4) if ious else None,
        "iou_min": round(float(np.min(ious)), 4) if ious else None,
        "iou_p10": round(float(np.percentile(ious, 10)), 4) if ious else None,
    }
    if deltas is not None and len(deltas):
        summary["delta_mean"] = [round(float(deltas[:, j].mean()), 1) for j in range(4)]
        summary["delta_absmax"] = [round(float(np.abs(deltas[:, j]).max()), 1) for j in range(4)]
        # 越界/内切 (对人工 GT; GT 按"宁大勿小"画得偏松 → 越出 GT 必越出产品, 反之未必,
        # 即 overshoot 是真实越界的下界)。delta=pred-gt: x1/y1 负=左/上越出, x2/y2 正=右/下越出
        over = np.maximum.reduce([np.maximum(0.0, -deltas[:, 0]), np.maximum(0.0, -deltas[:, 1]),
                                  np.maximum(0.0, deltas[:, 2]), np.maximum(0.0, deltas[:, 3])])
        inset = np.maximum.reduce([np.maximum(0.0, deltas[:, 0]), np.maximum(0.0, deltas[:, 1]),
                                   np.maximum(0.0, -deltas[:, 2]), np.maximum(0.0, -deltas[:, 3])])
        summary["overshoot_imgs"] = int((over > 0).sum())
        summary["overshoot_max_px"] = round(float(over.max()), 1)
        summary["inset_mean_px"] = round(float(inset.mean()), 1)
        summary["inset_max_px"] = round(float(inset.max()), 1)
    for m in ("snap", "fallback", "none"):
        n = sum(1 for r in rows if r.get("snap_modes") and r["snap_modes"].count(m))
        if n:
            summary[f"snap_{m}_edges"] = n

    report = {"weights": args.weights, "imgsz": args.imgsz, "conf": args.conf,
              "images_dir": str(images_dir),
              "snap": None if not args.snap_inset else {
                  "band_ratio": args.band_ratio, "safety_px": args.safety_px,
                  "min_contrast": args.min_contrast, "fallback_ratio": args.fallback_ratio},
              "rows": rows, "summary": summary}
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\ninfer_val: total={summary['total']} detected={summary['detected']} "
          f"missed={summary['missed']}")
    if ious:
        print(f"  IoU: mean={summary['iou_mean']} p10={summary['iou_p10']} min={summary['iou_min']}")
    if "delta_mean" in summary:
        print(f"  四边偏差 mean(x1,y1,x2,y2)={summary['delta_mean']} "
              f"absmax={summary['delta_absmax']}")
    if "overshoot_imgs" in summary:
        print(f"  越界(对GT): {summary['overshoot_imgs']}/{summary['total']} 张 "
              f"max={summary['overshoot_max_px']}px | 内切 mean={summary['inset_mean_px']}px "
              f"max={summary['inset_max_px']}px")
    if any(k.startswith("snap_") for k in summary):
        print(f"  边模式: {', '.join(f'{k[5:]}={v}' for k, v in summary.items() if k.startswith('snap_'))}"
              f" (共 {4 * sum(1 for r in rows if r.get('snap_modes'))} 边)")
    print(f"  报告: {out_dir / 'report.json'}")
    if not args.no_vis:
        print(f"  可视化: {vis_dir}/ ({len(rows)} 张)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
