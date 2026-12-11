"""ultralytics YOLO 训练封装。device 自适应: cuda > mps > cpu。"""

import torch
from ultralytics import YOLO


def _mps_available() -> bool:
    return getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def pick_device(setting: str) -> str:
    """setting: 'auto' 或显式 'cuda'/'mps'/'cpu'。显式值直接返回。"""
    if setting != "auto":
        return setting
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


def run_train(cfg: dict, data_yaml: str):
    """按 configs/train.yaml 训练。返回 ultralytics train() 返回值。"""
    device = pick_device(cfg["device"])
    print(f"train: device={device} model={cfg['model']} imgsz={cfg['imgsz']}")
    model = YOLO(cfg["model"])
    return model.train(
        data=data_yaml,
        imgsz=int(cfg["imgsz"]),
        epochs=int(cfg["epochs"]),
        batch=int(cfg["batch"]),
        patience=int(cfg["patience"]),
        device=device,
        project=cfg["project"],
        name=cfg["name"],
    )
