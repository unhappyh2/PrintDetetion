"""单图推理脚本: input 实时图 → output 带预测框图, 模拟替代人工画框。

用法 (4070, 已训练权重):
    uv run python scripts/yolo/infer_one.py --image <实时图路径> \
        --weights models/yolo/train/weights/best.pt --out outputs/yolo/infer

产物:
    outputs/yolo/infer/<图名>_pred.jpg          可视化: 红=CNN 框
    outputs/yolo/infer/<图名>_pred.json         final.box (原图坐标系, 已 clamp 到图像边界) + conf

纯 CNN 输出 (无精修): 实测 IoU 0.978–0.995, 边缘偶有 ~0.5% 图宽外扩,
在"粗定位 + 阶段二精修"架构的设计容差内, 不做后处理收紧。
不依赖 CLI/管线, 独立可跑 — 也供软件集成方参考调用逻辑。
"""

import argparse
import json
from pathlib import Path

import cv2 as cv


def main() -> int:
    parser = argparse.ArgumentParser(description="单图推理: 图进, 带框图出")
    parser.add_argument("--image", required=True, help="实时图路径")
    parser.add_argument("--weights", required=True, help="训练权重 (.pt)")
    parser.add_argument("--out", default="outputs/yolo/infer", help="输出目录")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="网络输入边长 (须与训练一致)")
    args = parser.parse_args()

    img_path = Path(args.image)
    if not img_path.is_file():
        raise FileNotFoundError(f"图像不存在: {img_path}")

    # 原图 (彩色读入, 可视化好看; 灰度信息无损保留在亮度通道)
    img = cv.imread(str(img_path))
    if img is None:
        raise ValueError(f"OpenCV 解码失败: {img_path}")
    H, W = img.shape[:2]

    from ultralytics import YOLO
    model = YOLO(args.weights)
    results = model.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False)
    result = results[0] if isinstance(results, (list, tuple)) else results
    det = getattr(result, "boxes", None)
    boxes = []
    if det is not None:
        for xyxy, conf in zip(det.xyxy, det.conf):
            x1, y1, x2, y2 = (float(v) for v in xyxy.tolist())
            # clamp 到图像边界: 模型偶发边缘外扩, 只许框内不许出图
            boxes.append({
                "box": [round(min(max(x1, 0.0), W - 1), 2), round(min(max(y1, 0.0), H - 1), 2),
                        round(min(max(x2, 0.0), W - 1), 2), round(min(max(y2, 0.0), H - 1), 2)],
                "conf": round(float(conf), 4),
            })

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 选最优 CNN 框作为 final
    best = max(boxes, key=lambda b: b["conf"]) if boxes else None
    final_box = best["box"] if best else None
    final_src = "cnn" if best else "none"

    # 可视化: 红 = CNN 框; 8K 直接存会很大 — 缩到长边 2000
    vis = img.copy()
    thickness = max(3, W // 500)
    if best is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in best["box"])
        cv.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), thickness)
        tag = f"conf={best['conf']:.2f}"
        cv.putText(vis, tag, (x1, max(40, y1 - 15)),
                   cv.FONT_HERSHEY_SIMPLEX, max(1.5, W / 1200), (0, 0, 255),
                   max(2, thickness // 2), cv.LINE_AA)
    else:
        cv.putText(vis, "NO DETECTION", (50, 100),
                   cv.FONT_HERSHEY_SIMPLEX, max(2.0, W / 900), (0, 0, 255),
                   max(3, thickness), cv.LINE_AA)

    r = 2000 / max(H, W)
    if r < 1.0:
        vis = cv.resize(vis, (int(W * r), int(H * r)), interpolation=cv.INTER_AREA)

    stem = img_path.stem
    vis_path = out_dir / f"{stem}_pred.jpg"
    cv.imwrite(str(vis_path), vis)

    payload = {
        "image": img_path.name,
        "width": W,
        "height": H,
        "weights": args.weights,
        "conf_thresh": args.conf,
        "detections": boxes,  # CNN 框全列 (已 clamp)
        # 软件应采用 final.box
        "final": {
            "box": final_box,
            "source": final_src,          # cnn | none
            "conf": best["conf"] if best else None,
        },
    }
    json_path = out_dir / f"{stem}_pred.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    n = len(boxes)
    print(f"infer: {img_path.name} ({W}x{H}) -> {n} 个框")
    if best is not None:
        print(f"  cnn:   box={best['box']} conf={best['conf']}")
        print(f"  final: box={final_box} source={final_src}")
    print(f"  可视化: {vis_path}")
    print(f"  坐标:   {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
