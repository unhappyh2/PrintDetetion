import argparse
from pathlib import Path

from .config import check, load_yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description="单品 SegFormer 分割")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "train", "infer", "export"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/segformer/segmentation.yaml")
        p.add_argument("--out", required=name != "prepare", type=Path,
                       help="新输出路径，整套准备时默认放在数据根目录下的 cache/")
        if name == "prepare":
            source = p.add_mutually_exclusive_group(required=True)
            source.add_argument("--root", type=Path,
                                help="批次根目录: 每个子目录 (批次) 含 images/{train,val} 与 labels/{train,val}；cache 默认放根目录 cache/，已存在则增量更新")
            source.add_argument("--images", type=Path, help="仅处理单组图片，须提供 --labels 和 --out")
            p.add_argument("--labels", type=Path)
        if name == "infer":
            p.add_argument("--images", required=True, type=Path)
            p.add_argument("--labels", type=Path)
        if name in ("infer", "export"):
            p.add_argument("--weights", required=True, type=Path)
        if name == "train":
            p.add_argument("--data", required=True, type=Path)
            p.add_argument("--progress", choices=("auto", "always", "off"), default="auto",
                           help="auto 终端进度条或分段日志，always 强制进度条，off 仅每轮摘要")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    check(cfg)
    if args.cmd == "prepare":
        from .data import prepare, prepare_dataset
        if args.root is not None:
            if args.labels is not None:
                parser.error("--root 自动读取 labels/train 和 labels/val，请去掉 --labels")
            result = prepare_dataset(args.root, args.out or args.root / "cache", cfg)
        else:
            if args.labels is None or args.out is None:
                parser.error("单组模式需要 --images、--labels 和 --out")
            result = prepare(args.images, args.labels, args.out, cfg)
    elif args.cmd == "train":
        from .train import train
        train(args.data, args.out, cfg, progress=args.progress)
        return
    elif args.cmd == "export":
        from .network import export
        result = export(args.weights, args.out, cfg)
    else:
        from .infer import infer
        result = infer(args.images, args.labels, args.weights, args.out, cfg)
    print(result)


if __name__ == "__main__":
    main()
