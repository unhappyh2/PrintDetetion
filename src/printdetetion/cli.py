"""命令行入口: preannotate / split / train / export / verify。

train/export/verify 在分支内惰性导入 — preannotate/split 不付 torch 导入开销。
"""

import argparse
from pathlib import Path

from printdetetion.config import load_json, load_yaml
from printdetetion.dataset import make_split
from printdetetion.preannotate import run_preannotate

DEFAULT_PREANNOTATE_CFG = "configs/preannotate.json"
DEFAULT_TRAIN_CFG = "configs/train.yaml"
DEFAULT_VERIFY_CFG = "configs/verify.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="printdetetion", description="8K/16K 印刷检测粗定位 (阶段一)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preannotate", help="半自动预标注")
    p.add_argument("--images", required=True, help="原图目录")
    p.add_argument("--labels", required=True, help="YOLO txt 输出目录")
    p.add_argument("--thumbs", required=True, help="带框缩略图输出目录")
    p.add_argument("--skip", required=True, help="skip 报告 JSON 路径")
    p.add_argument("--config", default=DEFAULT_PREANNOTATE_CFG)

    p = sub.add_parser("split", help="train/val 划分")
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--yaml", required=True, help="输出的 dataset.yaml 路径")
    p.add_argument("--val-ratio", type=float, default=0.1)

    p = sub.add_parser("train", help="YOLO 训练")
    p.add_argument("--config", default=DEFAULT_TRAIN_CFG)
    p.add_argument("--data", required=True, help="dataset.yaml 路径")

    p = sub.add_parser("export", help="pt → ONNX")
    p.add_argument("--weights", required=True)
    p.add_argument("--config", default=DEFAULT_VERIFY_CFG)

    p = sub.add_parser("verify", help="ONNX 推理验证 → boxes.json")
    p.add_argument("--onnx", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True, help="boxes.json 输出路径")
    p.add_argument("--config", default=DEFAULT_VERIFY_CFG)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "preannotate":
        params = load_json(args.config)
        run_preannotate(
            images_dir=Path(args.images), labels_dir=Path(args.labels),
            thumbs_dir=Path(args.thumbs), skip_path=Path(args.skip), params=params,
        )
    elif args.cmd == "split":
        make_split(
            images_dir=Path(args.images), labels_dir=Path(args.labels),
            dataset_root=Path(args.dataset_root), yaml_path=Path(args.yaml),
            val_ratio=args.val_ratio,
        )
    elif args.cmd == "train":
        from printdetetion.train import run_train

        cfg = load_yaml(args.config)
        run_train(cfg, data_yaml=args.data)
    elif args.cmd == "export":
        from printdetetion.export import run_export

        cfg = load_json(args.config)
        out = run_export(args.weights, cfg)
        print(f"export: {out}")
    elif args.cmd == "verify":
        from printdetetion.verify import run_verify

        cfg = load_json(args.config)
        run_verify(args.onnx, Path(args.images), Path(args.out), cfg)
    return 0


COMMANDS = {"preannotate", "split", "train", "export", "verify"}
