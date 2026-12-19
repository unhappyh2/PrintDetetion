"""配置文件加载。所有参数从 configs/yolo/ 读, 禁止硬编码 (agent.md 红线 3.4)。"""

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
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射: {p}")
    return data


def load_yaml(path: str | Path) -> dict:
    p = _resolve(path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射: {p}")
    return data
