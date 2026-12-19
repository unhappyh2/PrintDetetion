import pytest

from yolo.cli import build_parser, COMMANDS


def test_parser_has_all_subcommands():
    for name in ("preannotate", "split", "train", "export", "verify"):
        assert name in COMMANDS


def test_parse_preannotate_args():
    parser = build_parser()
    ns = parser.parse_args(["preannotate", "--images", "/imgs", "--labels", "/labels",
                            "--thumbs", "/thumbs", "--skip", "/skip.json",
                            "--config", "/cfg.json"])
    assert ns.cmd == "preannotate"
    assert ns.images == "/imgs"
    assert ns.config == "/cfg.json"


def test_parse_split_args():
    parser = build_parser()
    ns = parser.parse_args(["split", "--images", "/i", "--labels", "/l",
                            "--dataset-root", "/ds", "--yaml", "/y.yaml"])
    assert ns.cmd == "split"
    assert ns.dataset_root == "/ds"


def test_parse_train_args():
    parser = build_parser()
    ns = parser.parse_args(["train", "--config", "/t.yaml", "--data", "/d.yaml"])
    assert ns.cmd == "train"
    assert ns.data == "/d.yaml"


def test_parse_export_and_verify_args():
    parser = build_parser()
    ns = parser.parse_args(["export", "--weights", "best.pt"])
    assert ns.cmd == "export"
    assert ns.weights == "best.pt"
    ns = parser.parse_args(["verify", "--onnx", "m.onnx", "--images", "/i",
                            "--out", "/o.json", "--config", "/v.json"])
    assert ns.cmd == "verify"
    assert ns.onnx == "m.onnx"
    assert ns.out == "/o.json"


def test_main_dispatches_preannotate(monkeypatch, tmp_path):
    from yolo import cli
    called = {}

    def fake_run(**kw):
        called.update(kw)

    monkeypatch.setattr(cli, "run_preannotate", fake_run)
    cli.main(["preannotate", "--images", str(tmp_path), "--labels", str(tmp_path),
              "--thumbs", str(tmp_path), "--skip", str(tmp_path / "s.json"),
              "--config", "configs/yolo/preannotate.json"])
    assert "images_dir" in called
    assert "params" in called


def test_main_dispatches_split(monkeypatch, tmp_path):
    from yolo import cli
    called = {}

    def fake_split(**kw):
        called.update(kw)
        return {}

    monkeypatch.setattr(cli, "make_split", fake_split)
    cli.main(["split", "--images", str(tmp_path), "--labels", str(tmp_path),
              "--dataset-root", str(tmp_path / "ds"), "--yaml", str(tmp_path / "y.yaml")])
    assert "images_dir" in called
    assert "val_ratio" in called


def test_main_train_branch_lazy_imports(monkeypatch, tmp_path):
    """train 分支: 惰性导入 run_train (避免其他子命令付 torch 导入), 传参正确。"""
    from yolo import cli
    import yolo.train as train_mod

    calls = {}

    def fake_train(cfg, data_yaml):
        calls["cfg"] = cfg
        calls["data"] = data_yaml
        return None

    monkeypatch.setattr(train_mod, "run_train", fake_train)
    (tmp_path / "t.yaml").write_text("model: yolov8n.pt\nimgsz: 640\nepochs: 1\nbatch: 2\n"
                                     "patience: 3\ndevice: cpu\nproject: models\nname: t\n")
    cli.main(["train", "--config", str(tmp_path / "t.yaml"), "--data", "/d.yaml"])
    assert calls["data"] == "/d.yaml"
    assert calls["cfg"]["model"] == "yolov8n.pt"


def test_main_export_branch(monkeypatch):
    from yolo import cli
    import yolo.export as export_mod

    calls = {}

    def fake_export(weights, cfg):
        calls.update(weights=weights, cfg=cfg)
        return "out.onnx"

    monkeypatch.setattr(export_mod, "run_export", fake_export)
    from yolo.config import load_json, load_yaml
    cli.main(["export", "--weights", "best.pt"])
    assert calls["weights"] == "best.pt"
    assert calls["cfg"] == load_json("configs/yolo/verify.json")
    assert calls["cfg"]["imgsz"] == load_yaml("configs/yolo/train.yaml")["imgsz"]


def test_main_verify_branch(monkeypatch, tmp_path):
    from yolo import cli
    import yolo.verify as verify_mod

    calls = {}

    def fake_verify(onnx_path, images_dir, out_json, cfg):
        calls.update(onnx=onnx_path, images=images_dir, out=out_json, cfg=cfg)
        return {}

    monkeypatch.setattr(verify_mod, "run_verify", fake_verify)
    cli.main(["verify", "--onnx", "m.onnx", "--images", str(tmp_path),
              "--out", str(tmp_path / "b.json"), "--config", "configs/yolo/verify.json"])
    assert calls["onnx"] == "m.onnx"
    assert calls["cfg"]["conf"] == 0.25
