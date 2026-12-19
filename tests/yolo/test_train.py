import pytest

from yolo.train import pick_device, run_train


def test_pick_device_explicit_override(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert pick_device("cpu") == "cpu"
    assert pick_device("mps") == "mps"


def test_pick_device_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("yolo.train._mps_available", lambda: True)
    assert pick_device("auto") == "cuda"


def test_pick_device_auto_falls_to_mps(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("yolo.train._mps_available", lambda: True)
    assert pick_device("auto") == "mps"


def test_pick_device_auto_cpu_last(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("yolo.train._mps_available", lambda: False)
    assert pick_device("auto") == "cpu"


def test_run_train_passes_args_to_ultralytics(monkeypatch, tmp_path):
    calls = {}

    class FakeYOLO:
        def __init__(self, model):
            calls["model"] = model

        def train(self, **kw):
            calls["train"] = kw
            return "result"

    monkeypatch.setattr("yolo.train.YOLO", FakeYOLO)
    cfg = {
        "model": "yolov8n.pt", "imgsz": 640, "epochs": 5, "batch": 4,
        "patience": 3, "device": "cpu", "project": str(tmp_path), "name": "t",
    }
    out = run_train(cfg, data_yaml=str(tmp_path / "d.yaml"))
    assert out == "result"
    assert calls["model"] == "yolov8n.pt"
    assert calls["train"]["data"] == str(tmp_path / "d.yaml")
    assert calls["train"]["imgsz"] == 640
    assert calls["train"]["device"] == "cpu"


def test_run_train_passes_through_augmentation_keys(monkeypatch, tmp_path):
    """封装键之外的键 (如 mosaic) 应原样透传给 ultralytics train()。"""
    calls = {}

    class FakeYOLO:
        def __init__(self, model):
            calls["model"] = model

        def train(self, **kw):
            calls["train"] = kw
            return "result"

    monkeypatch.setattr("yolo.train.YOLO", FakeYOLO)
    cfg = {
        "model": "yolov8n.pt", "imgsz": 1280, "epochs": 5, "batch": 4,
        "patience": 3, "device": "cpu", "project": str(tmp_path), "name": "t",
        "mosaic": 0.0, "close_mosaic": 0,
    }
    run_train(cfg, data_yaml=str(tmp_path / "d.yaml"))
    assert calls["train"]["mosaic"] == 0.0
    assert calls["train"]["close_mosaic"] == 0
    # 透传不应把封装自身消费的键重复塞进 kwargs (如 project 以绝对路径出现一次)
    assert calls["train"]["project"] == str(tmp_path.resolve())
