"""Model-only checks with synthetic masks and logits, no optimizer steps."""
import json
import math

import numpy as np
import pytest
import torch

from segformer import data, train
from segformer.config import check, load_yaml


@pytest.fixture
def cfg():
    return load_yaml("configs/segformer/segmentation_v2.yaml")


def test_v2_recipe_and_guardrails(cfg):
    check(cfg)
    assert cfg["size"] == 1536 and cfg["batch"] == 1
    assert cfg["gate"]["inset_px"] == 0
    assert cfg["model"] == "models/segformer/b2-05/best"
    for key, value in [("tolerance_px", -1), ("outer_px", 50), ("inside_px", 0),
                       ("tolerance_weight", 0), ("fp", 1.0)]:
        with pytest.raises(ValueError, match="boundary"):
            check(dict(cfg, boundary=dict(cfg["boundary"], **{key: value})))


def test_cache_scales_each_sample_and_never_uses_padding_as_background(cfg, tmp_path):
    cfg["size"] = 64
    y = np.full((64, 64), 255, np.uint8)
    y[16:48] = 0
    y[16:48, 20:44] = 1
    rows = []
    for i, shape in enumerate([[320, 640], [160, 320]]):
        name = f"{i}.png"
        data.write(tmp_path/"images"/name, y)
        data.write(tmp_path/"masks"/name, y)
        rows.append(dict(name=name, shape=shape))
    meta = dict(size=64, fill=114, rows=rows)
    (tmp_path/"index.json").write_text(json.dumps(meta))
    pairs = train.Pairs(tmp_path, cfg)
    _, _, w, beyond = pairs[0]
    assert w[16, [7, 8, 14, 15, 19, 20, 24, 25]].tolist() == pytest.approx(
        [1, 4, 4, .3, .3, 2, 2, 1])
    assert not w[:16].any() and not beyond[:16].any()
    assert beyond[16, 14]
    assert not beyond[16, 15:44].any()
    assert pairs[1][2][16, 14].item() == pytest.approx(.3)
    del rows[0]["shape"]
    (tmp_path/"index.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="prepare"):
        train.Pairs(tmp_path, cfg)


@pytest.mark.parametrize("label", [0, 1])
def test_empty_and_full_masks_have_no_phantom_boundary(cfg, label):
    from segformer.boundary import boundary_maps
    y = np.full((32, 32), label, np.uint8)
    y[:5] = 255
    w, beyond = boundary_maps(y, (220, 320), cfg["boundary"])
    np.testing.assert_array_equal(w, y != 255)
    np.testing.assert_array_equal(beyond, y == 0)


def test_both_terms_use_weights_and_ignore_padding(cfg):
    from segformer.boundary import boundary_loss
    y = torch.tensor([[[1, 0, 0, 255]]])
    weights = torch.tensor([[[2., .3, 4., 0.]]])
    logits = torch.zeros(1, 2, 1, 4, requires_grad=True)
    loss = boundary_loss(logits, y, weights, cfg["boundary"])
    # Weighted TP=1, FP=2.15, FN=1 with Laplace smoothing of 1.
    expected = math.log(2) + 1 - 2 / (2 + .6*2.15 + .4)
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    grad = logits.grad[0, 1, 0]
    assert grad[0] < 0 < grad[1] < grad[2] and grad[3] == 0
    assert (grad[2]/grad[1]).item() == pytest.approx(4/.3)


def test_validation_separates_label_overflow_from_beyond_tolerance(cfg):
    y = torch.tensor([[[1, 1, 0, 0, 255]]])
    w = torch.tensor([[[2., 2., .3, 4., 0.]]])
    beyond = torch.tensor([[[False, False, False, True, False]]])
    def evaluate(values):
        fg = torch.tensor([[values]], dtype=torch.float32)
        batches = [(torch.stack([-fg, fg], 1), y, w, beyond)]
        return train.validate(torch.nn.Identity(), batches, "cpu", "off", cfg["boundary"])
    ok = evaluate([1, 1, 1, -1, 1])
    leak = evaluate([1, 1, -1, 1, 1])
    miss = evaluate([1, -1, -1, -1, 1])
    assert ok["val_mean_iou"] == leak["val_mean_iou"] == pytest.approx(2/3)
    assert ok["val_overflow_images"] == 0 and leak["val_overflow_images"] == 1
    assert ok["val_score"] == 1 > leak["val_score"]
    assert leak["val_score"] == pytest.approx(2/2.6)
    assert miss["val_recall"] == .5 and miss["val_score"] < 1


def test_v2_preserves_better_starting_checkpoint(cfg, tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock
    cfg.update(device="cpu", patience=1, size=64, model=str(tmp_path/"best"))
    (tmp_path/"best").mkdir()
    for split in ["train", "val"]:
        folder = tmp_path/split
        y = np.zeros((64, 64), np.uint8)
        y[5:55, 8:56] = 1
        name = split + ".png"
        data.write(folder/"images"/name, y)
        data.write(folder/"masks"/name, y)
        meta = dict(size=64, fill=114, rows=[dict(name=name, shape=[640, 640])])
        (folder/"index.json").write_text(json.dumps(meta))
    base = Mock()
    base.save_pretrained.side_effect = lambda path: path.mkdir(exist_ok=True)
    load = Mock(return_value=base)
    monkeypatch.setattr(train.SegformerForSemanticSegmentation, "from_pretrained", load)
    monkeypatch.setattr(train, "Segmenter", lambda model: torch.nn.Identity())
    monkeypatch.setattr(torch.optim, "AdamW", Mock())
    monkeypatch.setattr(torch.amp, "GradScaler", Mock())
    baseline = dict(val_score=.99, val_mean_iou=.95, val_recall=.97,
                    val_overflow_images=0, val_overflow_pixels=0)
    worse = dict(baseline, val_score=.98, val_mean_iou=.96, val_overflow_images=1)
    monkeypatch.setattr(train, "validate", Mock(side_effect=[baseline, worse]))
    out = tmp_path/"v2"
    train.train(tmp_path, out, cfg, progress="off")
    assert load.call_args.kwargs["local_files_only"]
    history = [json.loads(line) for line in (out/"history.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in history] == [0, 1]
    assert history[1]["best_epoch"] == 0 and history[1]["best_score"] == .99
    assert (out/"best/pipeline.json").is_file()
    assert "超容差" in capsys.readouterr().out


def test_batch_score_counts_empty_belt_false_alarms(cfg):
    y = torch.tensor([[[0, 0, 255]], [[0, 0, 255]], [[1, 1, 255]]])
    fg = torch.tensor([[[-1., -1., 1.]], [[1., -1., -1.]], [[1., 1., 1.]]])
    batch = (torch.stack([-fg, fg], 1), y, (y != 255).float(), y == 0)
    result = train.validate(torch.nn.Identity(), [batch], "cpu", "off", cfg["boundary"])
    assert result["val_overflow_images"] == result["val_overflow_pixels"] == 1
    assert result["val_score"] == pytest.approx(2/3)
    assert result["val_recall"] == 1
