import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

import yolo.verify as verify


def _fake_session(monkeypatch, boxes_xywh, confs):
    """伪 onnxruntime session: 输出 (1, 5, N) XYWH+conf 格式。"""
    class FakeOutput:
        name = "input"

        def __init__(self, arr):
            self._arr = arr

        @property
        def shape(self):
            return self._arr.shape

    class FakeSession:
        def __init__(self, path, providers=None):
            self.path = path

        def get_inputs(self):
            return [FakeOutput(np.zeros((1, 3, 640, 640)))]

        def run(self, out_names, feeds):
            n = len(boxes_xywh)
            arr = np.zeros((1, 5, n), dtype=np.float32)
            for k, (x, y, w, h) in enumerate(boxes_xywh):
                arr[0, 0, k], arr[0, 1, k], arr[0, 2, k], arr[0, 3, k] = x, y, w, h
                arr[0, 4, k] = confs[k]
            return [arr]

    monkeypatch.setattr(verify, "ort", type("m", (), {"InferenceSession": FakeSession}))


def test_run_verify_writes_boxes_json(tmp_path, monkeypatch):
    # 640x640 原图, r=1, pad=0 — 推理框即原图框, 便于精确断言
    img = np.zeros((640, 640), dtype=np.uint8)
    img[100:300, 200:500] = 220
    img_path = tmp_path / "img.jpg"
    cv.imwrite(str(img_path), img)

    # letterbox 空间框 (xywh): x=200..500, y=100..300
    _fake_session(monkeypatch, [(350.0, 200.0, 300.0, 200.0)], [0.92])
    cfg = {"imgsz": 640, "conf": 0.25, "letterbox_fill": 114, "nms_iou": 0.5}
    out_json = tmp_path / "boxes.json"
    stats = verify.run_verify(
        onnx_path="fake.onnx", images_dir=tmp_path, out_json=out_json, cfg=cfg,
    )
    assert stats["total"] == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["meta"]["onnx"] == "fake.onnx"
    assert data["meta"]["imgsz"] == 640
    assert data["meta"]["conf"] == 0.25
    assert data["results"][0]["filename"] == "img.jpg"
    x1, y1, x2, y2 = data["results"][0]["box"]
    assert abs(x1 - 200.0) < 1.0 and abs(y1 - 100.0) < 1.0
    assert abs(x2 - 500.0) < 1.0 and abs(y2 - 300.0) < 1.0
    assert data["results"][0]["conf"] == pytest.approx(0.92, abs=1e-6)


def test_run_verify_below_conf_writes_no_box(tmp_path, monkeypatch):
    img = np.zeros((640, 640), dtype=np.uint8)
    cv.imwrite(str(tmp_path / "img.jpg"), img)
    _fake_session(monkeypatch, [(320.0, 320.0, 100.0, 100.0)], [0.10])
    cfg = {"imgsz": 640, "conf": 0.25, "letterbox_fill": 114, "nms_iou": 0.5}
    out_json = tmp_path / "boxes.json"
    stats = verify.run_verify("fake.onnx", tmp_path, out_json, cfg)
    assert stats["failed"] == 1
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["results"][0]["box"] is None
    assert data["results"][0]["conf"] is None


def test_run_verify_non_square_letterbox_path(tmp_path, monkeypatch):
    """480x640 → r=1, pad_y=80: 填充带/内容位置/tensor 契约端到端验证。"""
    img = np.zeros((480, 640), dtype=np.uint8)
    img[100:300, 200:500] = 220
    cv.imwrite(str(tmp_path / "wide.jpg"), img)

    fed = {}

    class FakeOutput:
        name = "input"

    class FakeSession:
        def __init__(self, path, providers=None):
            pass

        def get_inputs(self):
            return [FakeOutput()]

        def run(self, out_names, feeds):
            fed["tensor"] = feeds["input"]
            arr = np.zeros((1, 5, 1), dtype=np.float32)
            # letterbox 空间框 (xywh): x 不变, y 整体 +80 (pad_y): y1=180, y2=380 → 中心 280
            arr[0, 0, 0], arr[0, 1, 0], arr[0, 2, 0], arr[0, 3, 0] = 350.0, 280.0, 300.0, 200.0
            arr[0, 4, 0] = 0.9
            return [arr]

    monkeypatch.setattr(verify, "ort", type("m", (), {"InferenceSession": FakeSession}))
    cfg = {"imgsz": 640, "conf": 0.25, "letterbox_fill": 114, "nms_iou": 0.5}
    out_json = tmp_path / "boxes.json"
    verify.run_verify("fake.onnx", tmp_path, out_json, cfg)

    t = fed["tensor"]
    assert t.shape == (1, 3, 640, 640)
    assert t.dtype == np.float32
    # 填充带 = 114/255: 上下 (pad_y=80), 左右无 (pad_x=0)
    assert t[0, 0, 0, 0] == pytest.approx(114 / 255, abs=1e-6)
    assert t[0, 0, 639, 0] == pytest.approx(114 / 255, abs=1e-6)
    assert t[0, 0, 80, 0] == pytest.approx(0.0, abs=1e-6)  # 内容区首行, 原图背景 0
    assert t[0, 2, 559, 639] == pytest.approx(0.0, abs=1e-6)  # 内容区末行末列
    assert t[0, 1, 0, 0] == t[0, 2, 0, 0]  # 三通道一致 (灰度复制)
    # box 反算: letterbox y 减 pad_y=80 → 原图 y
    data = json.loads(out_json.read_text(encoding="utf-8"))
    x1, y1, x2, y2 = data["results"][0]["box"]
    assert abs(y1 - 100.0) < 1.0 and abs(x1 - 200.0) < 1.0
    assert abs(y2 - 300.0) < 1.0 and abs(x2 - 500.0) < 1.0
