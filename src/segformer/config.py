from pathlib import Path

import yaml


def load_yaml(path):
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} 需要 YAML 映射")
    return cfg


def check(cfg):
    if cfg["size"] < 32 or cfg["size"] % 32 or not 0 <= cfg["fill"] <= 255:
        raise ValueError("size 必须是 32 的正整数倍，fill 范围 0~255")
    g = cfg["gate"]
    if not (isinstance(g["inset_px"], int) and 0 <= g["inset_px"] <= g["max_loss_px"]):
        raise ValueError("请检查原图内缩量与验收上限")
    if not (0 < g["min_area"] <= g["max_area"] <= 1 and
            0 < g["min_aspect"] <= g["max_aspect"] and
            all(0 < g[k] <= 1 for k in ("threshold", "min_confidence", "conflict_ratio", "min_rectangularity"))):
        raise ValueError("分割门限无效")
    for key in ("epochs", "batch", "accumulate", "patience"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
