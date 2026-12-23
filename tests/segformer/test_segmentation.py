import json
import shutil
import subprocess

import cv2 as cv
import numpy as np
import pytest

from segformer import data, geometry, infer
from segformer.cli import main
from segformer.config import check, load_yaml


@pytest.fixture
def cfg():
    c = load_yaml("configs/segformer/segmentation.yaml")
    check(c)
    c.update(size=64, device="cpu")
    c["gate"]["inset_px"] = 2
    return c


def test_convert_polygons(tmp_path, cfg):
    im, lab = tmp_path/"原图", tmp_path/"标注"
    lab.mkdir()
    data.write(im/"样本.png", np.full((40, 80), 210, np.uint8))
    (lab/"样本.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n")
    out = tmp_path/"train"
    assert data.prepare(im, lab, out, cfg)["empty"] == 0
    y = data.read(out/"masks"/"样本.png")
    assert set(np.unique(y)) == {0, 1, 255}
    assert y[15, 32] == 255 and y[16, 32] == 0 and y[32, 32] == 1
    assert data.read(out/"images"/"样本.png")[0, 0] == 114
    with pytest.raises(FileExistsError):
        data.prepare(im, lab, out, cfg)


@pytest.mark.parametrize("text", ["0 0.5 0.5 1 1", "1 0 0 0 1 1 1", "0 nan 0 0 1 1 1",
                                  "0 0 0 0 1 1 1.1", "0 0 0 0 0 1 1"])
def test_bad_polygon(tmp_path, text):
    p = tmp_path/"a.txt"
    p.write_text(text)
    with pytest.raises(ValueError):
        data.reference(p, (80, 100))


def test_clamp_hole_and_inset(cfg):
    gray = np.zeros((100, 160), np.uint8)
    gray[5:95, 4:156] = 220
    gray[40:50, 45:70] = 0
    gray[:5, 75:84] = 255
    gate = dict(cfg["gate"], inset_px=30)
    r = geometry.locate(gray/255., gray, (10000, 16000), gate)
    assert r["roi"] == (430, 530, 15570, 9470)
    assert not r["is_fallback"]


def test_partial_recovered_and_empty_rejected(cfg):
    gray = np.zeros((100, 160), np.uint8)
    gray[10:90, 10:150] = 212
    prob = np.zeros(gray.shape)
    prob[50:90, 80:150] = .98
    r = geometry.locate(prob, gray, gray.shape, cfg["gate"])
    assert r["roi"] == (12, 12, 148, 88)
    assert r["is_fallback"] and r["reason_code"] == "SIZE_OUTLIER"
    gray[:] = 12
    r = geometry.locate(prob, gray, gray.shape, cfg["gate"])
    assert not r["success"] and r["reason_code"] == "FALLBACK_FAILED"


def test_conflict_and_safety(cfg):
    p = np.zeros((80, 160))
    p[:, :75] = p[:, 90:] = .99
    r = geometry.locate(p, (p*255).astype(np.uint8), p.shape, cfg["gate"])
    assert r["network_reason"] == "MULTI_CONFLICT" and not r["success"]
    assert geometry.restore((0, 0, 8, 8), (8, 8), (60, 60), 30) is None
    cfg["gate"]["inset_px"] = -1
    with pytest.raises(ValueError):
        check(cfg)


def test_acceptance_counts():
    gt = np.zeros((200, 400), np.uint8)
    gt[20:180, 10:390] = 1
    r = geometry.evaluate((40, 50, 360, 150), gt, 50)
    assert r["passed"] and r["inward_px"] == [30]*4 and r["fp"] == 0
    assert r["fn"] == 160*380-100*320
    leak = geometry.evaluate((9, 20, 390, 180), gt, 50)
    assert leak["fp"] == 160 and not leak["passed"]
    assert not geometry.evaluate((80, 20, 390, 180), gt, 50)["passed"]
    assert not geometry.evaluate(None, gt, 50)["passed"]
    assert geometry.evaluate(None, gt*0, 50)["passed"]


def test_batch_with_labels(tmp_path, cfg, monkeypatch):
    import yaml
    im = tmp_path/"images"
    data.write(im/"piece.png", np.full((320, 640), 190, np.uint8))
    (tmp_path/"piece.txt").write_text("0 0 0 1 0 1 1 0 1")
    (tmp_path/"config.yaml").write_text(yaml.safe_dump(cfg))
    def forward(x):
        assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
        return np.stack([np.zeros_like(x[:, 0]), x[:, 0]*10], axis=1)
    monkeypatch.setattr(infer, "predictor", lambda *args: forward)
    dest = tmp_path/"output"
    main(["infer", "--images", str(im), "--labels", str(tmp_path), "--out", str(dest),
          "--weights", "unused", "--config", str(tmp_path/"config.yaml")])
    report = json.loads((dest/"report.json").read_text())
    assert report["summary"]["passed"] == 1 and report["rows"][0]["roi"] == [2, 2, 638, 318]
    mask = data.read(dest/"masks"/"piece.png")
    assert mask.shape == (320, 640) and cv.countNonZero(mask) == 636*316
    assert set(np.unique(mask)) == {0, 255}


def test_model_roundtrip_and_onnx(tmp_path, cfg):
    pytest.importorskip("transformers")
    import torch
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    from segformer.network import Segmenter, export
    from segformer.train import loss
    torch.manual_seed(3)
    model = SegformerForSemanticSegmentation(SegformerConfig(
        depths=[1]*4, hidden_sizes=[8, 16, 32, 64], num_attention_heads=[1, 2, 4, 8],
        decoder_hidden_size=16)).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        reference = model(x).logits
        net = Segmenter(model).eval()
        torch.testing.assert_close(reference, model(x).logits, atol=1e-5, rtol=1e-4)
        logits = net(x)
        target = torch.zeros((1, 64, 64), dtype=torch.long)
        target[:, :8] = 255
        alt = logits.clone()
        alt[:, 0, :8] = 100
        torch.testing.assert_close(loss(logits, target), loss(alt, target))
    weights = tmp_path/"best"
    model.save_pretrained(weights)
    (weights/"pipeline.json").write_text(json.dumps(cfg))
    path = tmp_path/"seg.onnx"
    export(weights, path, cfg)
    for file in (weights, path):
        got = infer.predictor(file, cfg)(x.numpy())
        np.testing.assert_allclose(got, logits.numpy(), atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not shutil.which("c++"), reason="需要 C++17 编译器")
def test_cpp_restores_same_pixel_edges(tmp_path):
    binary = tmp_path/"check"
    subprocess.run(["c++", "-std=c++17", "-Icpp/include", "tests/segformer/seg_geometry.cpp",
                    "-o", str(binary)], check=True)
    cases, expected = [], []
    for w, h in [(8192, 4096), (16384, 7201), (10264, 7282), (9999, 16000), (16384, 1024)]:
        # Same padded binary map as source for both coordinate implementations.
        _, nw, nh, x, y = data.letterbox_params(w, h, 2048)
        pred = np.zeros((2048, 2048), np.uint8)
        pred[y+3:y+nh-5, x+7:x+nw-8] = 1
        a, b, dw, dh = cv.boundingRect(pred)
        for inset in (20, 30, 50):
            cases.append(f"{w} {h} 2048 {inset} {a} {b} {a+dw} {b+dh}")
            expected.append(geometry.restore((a-x, b-y, a+dw-x, b+dh-y), (nh, nw), (h, w), inset))
    result = subprocess.run([str(binary)], input="\n".join(cases), text=True,
                            capture_output=True, check=True)
    assert [tuple(map(int, line.split())) for line in result.stdout.splitlines()] == expected


def test_large_scan_full_pipeline(cfg):
    """8K scan with a narrow top clamp, using deterministic synthetic logits."""
    cfg["size"] = 2048
    cfg["gate"]["inset_px"] = 30
    scan = np.full((4096, 8192), 20, np.uint8)
    scan[128:3968, 192:8000] = 230
    gt = (scan > 128).astype(np.uint8)
    scan[:128, 4000:4140] = 230

    def predict(x):
        score = (x[:, 0]-.5)*10
        return np.stack([-score, score], axis=1)

    row, mask, _ = infer.process(scan, predict, cfg)
    result = geometry.evaluate(row["roi"], gt, 50)
    assert row["success"] and not row["is_fallback"]
    assert result["passed"] and result["inward_px"] == [30]*4
    assert mask.shape == scan.shape and cv.countNonZero(mask) == (7808-60)*(3840-60)


def test_partial_dark_and_low_contrast(cfg):
    gray = np.full((100, 160), 15, np.uint8)
    gray[5:95, 4:156] = 18
    r = geometry.locate(np.full_like(gray, .55, dtype=float), gray, gray.shape, cfg["gate"])
    assert not r["success"] and r["network_reason"] == "LOW_CONF"
    assert r["fallback_reason"] == "LOW_CONTRAST"


def test_split_overlap_fails_before_loading_weights(tmp_path, cfg):
    pytest.importorskip("transformers")
    from segformer.train import train
    for split in ("train", "val"):
        folder = tmp_path/split
        folder.mkdir()
        (folder/"index.json").write_text(json.dumps(dict(size=cfg["size"], fill=cfg["fill"],
                                                       rows=[{"name": "one.png"}])))
    with pytest.raises(ValueError, match="同名"):
        train(tmp_path, tmp_path/"out", cfg)
