from printdetetion.export import build_export_args, run_export


def test_build_export_args_static_shape():
    cfg = {"imgsz": 640, "opset": 12}
    args = build_export_args(cfg)
    assert args["format"] == "onnx"
    assert args["imgsz"] == 640
    assert args["opset"] == 12
    assert args["dynamic"] is False
    assert args["half"] is False


def test_run_export_calls_ultralytics(monkeypatch):
    calls = {}

    class FakeYOLO:
        def __init__(self, model):
            calls["model"] = model

        def export(self, **kw):
            calls["export"] = kw
            return "out.onnx"

    monkeypatch.setattr("printdetetion.export.YOLO", FakeYOLO)
    out = run_export("best.pt", {"imgsz": 640, "opset": 12})
    assert out == "out.onnx"
    assert calls["model"] == "best.pt"
    assert calls["export"]["dynamic"] is False
    assert calls["export"]["format"] == "onnx"


def test_build_export_args_opset_default_is_production_branch():
    # configs/verify.json 不含 opset 键 → 生产恒走该默认分支 (TensorRT 兼容契约)
    args = build_export_args({"imgsz": 640})
    assert args["opset"] == 12
    assert args["format"] == "onnx"
