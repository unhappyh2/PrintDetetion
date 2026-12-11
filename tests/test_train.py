import pytest

from printdetetion.train import pick_device, run_train


def test_pick_device_explicit_override(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert pick_device("cpu") == "cpu"
    assert pick_device("mps") == "mps"


def test_pick_device_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("printdetetion.train._mps_available", lambda: True)
    assert pick_device("auto") == "cuda"


def test_pick_device_auto_falls_to_mps(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("printdetetion.train._mps_available", lambda: True)
    assert pick_device("auto") == "mps"


def test_pick_device_auto_cpu_last(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("printdetetion.train._mps_available", lambda: False)
    assert pick_device("auto") == "cpu"


def test_run_train_passes_args_to_ultralytics(monkeypatch, tmp_path):
    calls = {}

    class FakeYOLO:
        def __init__(self, model):
            calls["model"] = model

        def train(self, **kw):
            calls["train"] = kw
            return "result"

    monkeypatch.setattr("printdetetion.train.YOLO", FakeYOLO)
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
