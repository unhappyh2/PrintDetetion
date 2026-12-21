"""Terminal and file output checks. No checkpoints or real optimizer steps."""
import json
from unittest.mock import Mock

from segformer.config import load_yaml
from segformer.progress import duration, phase, show_epoch


def test_live_bar_has_batch_counter_metric_and_time(capsys):
    with phase("Train", 2, "always") as update:
        update(1, "Loss 0.40000")
        update(2, "Loss 0.30000")
    output = capsys.readouterr().out
    assert "100%" in output and "2/2" in output and "Loss 0.30000" in output
    assert "\r" in output and "<" in output


def test_redirected_output_and_off(capsys):
    with phase("Val", 30, "auto") as update:
        for n in range(1, 31):
            update(n, "IoU 95.00%")
    log = capsys.readouterr().out
    assert len(log.splitlines()) == 4 and "30/30" in log and "IoU 95.00%" in log
    assert "\r" not in log and "\x1b" not in log
    with phase("Train", 1, "off") as update:
        update(1, "Loss 1.0")
    assert not capsys.readouterr().out


def test_summary(capsys):
    row = dict(epoch=2, loss=.12, val_mean_iou=.98, peak_gpu_gib=8.5, seconds=62,
               best_epoch=1, best_val_mean_iou=.99, stale=1)
    show_epoch(row, 20, 3661)
    output = capsys.readouterr().out
    for part in ("98.00%", "99.00%", "8.50 GiB", "1/20", "00:01:02", "01:01:01"):
        assert part in output
    assert duration(90000) == "25:00:00"


def test_validation_reports_running_mean(capsys):
    import torch
    from segformer.train import validate
    y = torch.tensor([[[1, 0], [0, 255]]])
    logits = torch.zeros(1, 2, 2, 2)
    logits[0, 1, 0, 0] = 1
    logits[0, 1, 1, 1] = 1
    batches = [(logits, y), (torch.zeros_like(logits), y)]
    assert validate(torch.nn.Identity(), batches, torch.device("cpu")) == .5
    text = capsys.readouterr().out
    assert "IoU 100.00%" in text and "IoU 50.00%" in text


def test_epoch_history_and_early_stop(monkeypatch, tmp_path, capsys):
    import torch
    from segformer import train as t
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg.update(device="cpu", patience=1, epochs=5)
    out = tmp_path/"run"
    base = Mock()
    base.save_pretrained.side_effect = lambda folder: folder.mkdir(exist_ok=True)
    monkeypatch.setattr(t, "Pairs", lambda path, cfg: Mock(names=[path.name], **{"__len__": lambda _: 1}))
    monkeypatch.setattr(t, "DataLoader", lambda *args, **kw: [(torch.zeros(1), torch.zeros(1))])
    monkeypatch.setattr(t.SegformerForSemanticSegmentation, "from_pretrained", lambda *a, **kw: base)
    monkeypatch.setattr(t, "Segmenter", Mock())
    monkeypatch.setattr(t, "loss", lambda x, y: torch.tensor(.125))
    monkeypatch.setattr(t.torch.optim, "AdamW", Mock())
    monkeypatch.setattr(t.torch.amp, "GradScaler", Mock())
    monkeypatch.setattr(t, "validate", Mock(side_effect=[.96, .94]))
    result = t.train(tmp_path, out, cfg, progress="off")
    assert result["best_val_mean_iou"] == .96
    rows = [json.loads(line) for line in (out/"history.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[1]["stale"] == 1 and rows[1]["best_epoch"] == 1
    assert rows[1]["peak_gpu_gib"] is None and rows[1]["loss"] == .125
    text = capsys.readouterr().out
    assert "已更新最佳权重" in text and "触发早停" in text and "峰值显存" not in text
