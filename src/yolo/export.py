"""best.pt → ONNX。静态输入 (dynamic=False), opset 由配置控制。

TensorRT engine 生成在 4070 机器上执行:
  trtexec --onnx=models/yolo/train/weights/best.onnx --saveEngine=models/yolo/best_fp16.engine --fp16
"""

from ultralytics import YOLO

DEFAULT_OPSET = 12


def build_export_args(cfg: dict) -> dict:
    """静态输入 S×S (imgsz 由配置决定), 非动态, 非 half (TensorRT 端做 FP16)。"""
    return {
        "format": "onnx",
        "imgsz": int(cfg["imgsz"]),
        "opset": int(cfg.get("opset", DEFAULT_OPSET)),
        "dynamic": False,
        "half": False,
    }


def run_export(weights_path: str, cfg: dict) -> str:
    """导出 ONNX, 返回产物路径。"""
    model = YOLO(weights_path)
    return model.export(**build_export_args(cfg))
