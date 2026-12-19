"""ultralytics YOLO 训练封装。device 自适应: cuda > mps > cpu。"""

from pathlib import Path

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


# 封装自身消费的键; 其余 (如 mosaic 等增强参数) 原样透传给 ultralytics train()
_WRAPPER_KEYS = {"model", "imgsz", "epochs", "batch", "patience", "device", "project", "name"}


def run_train(cfg: dict, data_yaml: str):
    """按 configs/yolo/train.yaml 训练。返回 ultralytics train() 返回值。

    _WRAPPER_KEYS 之外的 yaml 键透传给 ultralytics train() (非法键会被其校验报错)。
    """
    device = pick_device(cfg["device"])
    print(f"train: device={device} model={cfg['model']} imgsz={cfg['imgsz']}")
    model = YOLO(cfg["model"])
    kw = dict(
        data=data_yaml,
        imgsz=int(cfg["imgsz"]),
        epochs=int(cfg["epochs"]),
        batch=int(cfg["batch"]),
        patience=int(cfg["patience"]),
        device=device,
        project=str(Path(cfg["project"]).resolve()),  # 相对路径会被 ultralytics 挂到 runs/detect 前缀下
        name=cfg["name"],
    )
    kw.update({k: v for k, v in cfg.items() if k not in _WRAPPER_KEYS})
    return model.train(**kw)
