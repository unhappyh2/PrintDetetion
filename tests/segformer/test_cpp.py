"""End-to-end check with a tiny local ONNX model, no downloaded weights."""
import json
import os
import sys
from pathlib import Path
import subprocess

import numpy as np
import pytest

from segformer import data, infer
from segformer.config import load_yaml


def test_cpp_vs_python(tmp_path):
    root = Path("outputs/segformer")
    default = root / "build" / "segformer_test"
    if sys.platform == "darwin" and (root / "build-mac" / "segformer_test").is_file():
        default = root / "build-mac" / "segformer_test"
    exe = Path(os.environ.get("SEGFORMER_TEST_EXE", default))
    if not exe.is_file() and "SEGFORMER_TEST_EXE" not in os.environ:
        pytest.skip("Build segformer_test first or set SEGFORMER_TEST_EXE")
    assert exe.is_file()
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h = onnx.helper
    model = tmp_path/"tiny.onnx"
    graph = h.make_graph([
        h.make_node("ReduceMean", ["image"], ["gray"], axes=[1], keepdims=1),
        h.make_node("Sub", ["gray", "mid"], ["shift"]),
        h.make_node("Mul", ["shift", "scale"], ["fg"]),
        h.make_node("Neg", ["fg"], ["bg"]),
        h.make_node("Concat", ["bg", "fg"], ["logits"], axis=1),
    ], "threshold", [h.make_tensor_value_info("image", 1, [1, 3, 64, 64])],
        [h.make_tensor_value_info("logits", 1, [1, 2, 64, 64])],
        [h.make_tensor("mid", 1, [], [.5]), h.make_tensor("scale", 1, [], [8])])
    onnx.save(h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 17)]), model)
    cfg = Path(__file__).with_name("pipeline.json")
    folder = tmp_path/"模板"
    img = np.full((85, 123, 3), 10, np.uint8)
    data.write(folder/"empty.png", img)
    img[5:-4, 8:-8] = [80, 220, 210]
    data.write(folder/"彩色.png", img)
    data.write(folder/"fallback.png", np.where(img[:, :, 1] > 20, 105, 10).astype(np.uint8))
    py, cpp = tmp_path/"py", tmp_path/"cpp"
    infer.infer(folder, None, model, py, load_yaml(cfg))
    args = [exe, model, cfg, folder, cpp]
    subprocess.run(args, check=True)
    def rows(directory):
        return {r["file"]: r for r in json.loads((directory/"report.json").read_text(encoding="utf-8"))["rows"]}
    actual = rows(cpp)
    assert actual["fallback.png"]["is_fallback"] and actual["fallback.png"]["success"]
    assert not actual["empty.png"]["success"]
    for name, ref in rows(py).items():
        for key in ("success", "roi", "is_fallback", "reason_code", "network_reason", "fallback_reason"):
            assert ref[key] == actual[name][key]
        assert np.array_equal(data.read(py/"masks"/name), data.read(cpp/"masks"/name))
    assert subprocess.run(args).returncode != 0
    bad = tmp_path/"bad.json"
    bad.write_text(json.dumps(dict(load_yaml(cfg), size=128)))
    assert subprocess.run([exe, model, bad, folder, tmp_path/"wrong"]).returncode != 0
    verify = [sys.executable, "scripts/segformer/compare.py", py, cpp]
    subprocess.run(verify, check=True)
    data.write(cpp/"masks"/"彩色.png", np.zeros(img.shape[:2], np.uint8))
    assert subprocess.run(verify).returncode != 0
