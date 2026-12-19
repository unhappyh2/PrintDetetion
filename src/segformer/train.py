"""Fine-tuning entry point, only called by the explicit train subcommand."""
import json

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation

from .data import read, tensor
from .network import Segmenter, device


class Pairs(Dataset):
    def __init__(self, root, cfg):
        self.root = root
        meta = json.loads((root / "index.json").read_text(encoding="utf-8"))
        if any(meta[k] != cfg[k] for k in ("size", "fill")):
            raise ValueError(f"{root}: 数据尺寸或补边值不匹配，请重新 prepare")
        self.names = [r["name"] for r in meta["rows"]]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        x = read(self.root / "images" / name)
        y = read(self.root / "masks" / name)
        return torch.from_numpy(tensor(x)), torch.from_numpy(y).long()


def loss(logits, target):
    ce = F.cross_entropy(logits, target, ignore_index=255)
    prob = logits.softmax(1)[:, 1] * (target != 255)
    fg = target == 1
    intersection = (prob * fg).sum((1, 2))
    dice = (2*intersection + 1) / (prob.sum((1, 2)) + fg.sum((1, 2)) + 1)
    return ce + 1 - dice.mean()


@torch.inference_mode()
def validate(net, loader, dev):
    net.eval()
    scores = []
    for x, y in loader:
        pred = (net(x.to(dev)).argmax(1).cpu() == 1) & (y != 255)
        gt = y == 1
        union = (pred | gt).sum((1, 2))
        hits = (pred & gt).sum((1, 2))
        scores.extend(torch.where(union > 0, hits / union, 1.).tolist())
    return sum(scores) / len(scores)


def train(data, out, cfg):
    torch.manual_seed(cfg["seed"])
    dev = device(cfg)
    train_set, val_set = (Pairs(data / split, cfg) for split in ("train", "val"))
    overlap = set(map(str.casefold, train_set.names)) & set(map(str.casefold, val_set.names))
    if overlap:
        raise ValueError(f"训练与验证集同名: {sorted(overlap)[:3]}")
    if out.exists():
        raise FileExistsError(out)
    loader = DataLoader(train_set, batch_size=cfg["batch"], shuffle=True)
    valid = DataLoader(val_set, batch_size=1)
    base = SegformerForSemanticSegmentation.from_pretrained(
        cfg["model"], num_labels=2, id2label={0: "background", 1: "product"},
        label2id={"background": 0, "product": 1})
    net = Segmenter(base).to(dev)
    optimizer = torch.optim.AdamW([
        {"params": base.segformer.parameters(), "lr": cfg["encoder_lr"]},
        {"params": base.decode_head.parameters(), "lr": cfg["decoder_lr"]},
    ], weight_decay=cfg["weight_decay"])
    amp = dev.type == "cuda" and cfg["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    acc = cfg["accumulate"]
    best, stale = -1., 0
    out.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, cfg["epochs"]+1):
        net.train()
        total = 0.
        optimizer.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(loader):
            with torch.autocast("cuda", enabled=amp):
                logits = net(x.to(dev))
            value = loss(logits, y.to(dev))
            if not torch.isfinite(value):
                raise FloatingPointError(f"epoch={epoch} batch={i} loss 非有限")
            total += value.item()
            group_size = min(acc, len(loader) - (i // acc)*acc)
            scaler.scale(value / group_size).backward()
            if (i+1) % acc == 0 or i+1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        score = validate(net, valid, dev)
        row = {"epoch": epoch, "loss": total/len(loader), "val_mean_iou": score}
        print(row, flush=True)
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(row), file=f)
        improved = score > best
        for tag in (["last", "best"] if improved else ["last"]):
            base.save_pretrained(out / tag)
            (out / tag / "pipeline.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        stale = 0 if improved else stale+1
        best = max(best, score)
        if stale >= cfg["patience"]:
            break
    return {"best_val_mean_iou": best, "weights": str(out / "best")}
