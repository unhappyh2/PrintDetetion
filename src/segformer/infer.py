"""Batch inference and original-resolution acceptance report."""
import json
from time import perf_counter

import cv2 as cv
import numpy as np

from .data import images, read, write, reference, letterbox, tensor
from .geometry import locate, evaluate


def predictor(weights, cfg):
    if weights.suffix.lower() == ".onnx":
        import onnxruntime as ort
        session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
        shape = session.get_inputs()[0].shape
        if shape != [1, 3, cfg["size"], cfg["size"]]:
            raise ValueError(f"ONNX 输入尺寸与配置不符 {shape}")
        return lambda x: session.run(["logits"], {"image": x})[0]

    import torch
    from .network import device, load
    net = load(weights, cfg)
    dev = device(cfg)

    @torch.inference_mode()
    def forward(x):
        with torch.autocast("cuda", enabled=dev.type == "cuda" and cfg["amp"]):
            return net(torch.from_numpy(x).to(dev)).cpu().numpy()
    return forward


def process(img, predict, cfg):
    start = perf_counter()
    canvas, area, _ = letterbox(img, cfg)
    x = tensor(canvas)[None]
    ready = perf_counter()
    logits = predict(x)
    done = perf_counter()
    if logits.shape != (1, 2, *canvas.shape) or not np.isfinite(logits).all():
        raise ValueError(f"输出维度错误或包含非有限值 {logits.shape}")
    diff = logits[0, 0] - logits[0, 1]
    prob = 1 / (1 + np.exp(np.clip(diff, -80, 80)))
    row = locate(prob[area], canvas[area], img.shape, cfg["gate"])
    mask = np.zeros(img.shape, np.uint8)
    preview = cv.cvtColor(canvas[area], cv.COLOR_GRAY2BGR)
    if row["roi"]:
        a, b, c, d = row["roi"]
        mask[b:d, a:c] = 255
        h, w = img.shape
        ph, pw = preview.shape[:2]
        cv.rectangle(preview, (round(a*pw/w), round(b*ph/h)),
                     (round((c-1)*pw/w), round((d-1)*ph/h)), (0, 220, 0), 2)
    end = perf_counter()
    row.update(preprocess_ms=(ready-start)*1000, infer_ms=(done-ready)*1000,
               postprocess_ms=(end-done)*1000, total_ms=(end-start)*1000)
    return row, mask, preview


def infer(folder, labels, weights, out, cfg):
    paths = images(folder)
    if out.exists():
        raise FileExistsError(out)
    predict = predictor(weights, cfg)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in paths:
        img = read(path)
        row, mask, preview = process(img, predict, cfg)
        row["file"] = path.name
        write(out / "masks" / (path.stem+".png"), mask)
        del mask
        if labels is not None:
            gt = reference(labels / (path.stem+".txt"), img.shape)
            row.update(evaluate(row["roi"], gt, cfg["gate"]["max_loss_px"]))
            del gt
        write(out / "vis" / (path.stem+".jpg"), preview)
        del img
        rows.append(row)
    times = [r["total_ms"] for r in rows]
    summary = dict(total=len(rows), success_rate=sum(r["success"] for r in rows)/len(rows),
                   fallback_rate=sum(r["is_fallback"] for r in rows)/len(rows),
                   mean_ms=sum(times)/len(rows), max_ms=max(times))
    if labels is not None:
        summary.update(passed=sum(r["passed"] for r in rows),
                       leaking_images=sum(r["fp"] > 0 for r in rows),
                       fp_pixels=sum(r["fp"] for r in rows), fn_pixels=sum(r["fn"] for r in rows))
    report = dict(weights=str(weights), config=cfg, summary=summary, rows=rows)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
