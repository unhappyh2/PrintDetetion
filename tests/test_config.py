import json
from pathlib import Path

import pytest

from printdetetion.config import load_json, load_yaml


def test_load_json_reads_keys(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"a": 1}))
    assert load_json(p) == {"a": 1}


def test_load_json_missing_file_error_message(tmp_path):
    p = tmp_path / "nope.json"
    with pytest.raises(FileNotFoundError, match="nope.json"):
        load_json(p)


def test_load_yaml_reads_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: yolov8n.pt\nepochs: 100\n")
    cfg = load_yaml(p)
    assert cfg["model"] == "yolov8n.pt"
    assert cfg["epochs"] == 100


def test_load_yaml_missing_file_error_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        load_yaml(tmp_path / "nope.yaml")
