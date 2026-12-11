"""配置文件加载。所有参数从 configs/ 读, 禁止硬编码 (agent.md 红线 3.4)。"""

import json
from pathlib import Path

import yaml


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_json(path: str | Path) -> dict:
    p = _resolve(path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml(path: str | Path) -> dict:
    p = _resolve(path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
