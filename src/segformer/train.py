"""Fine-tuning entry point, only called by the explicit train subcommand."""
import json
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation

from .data import read, tensor
from .network import Segmenter, device
from .progress import duration, phase, show_epoch, show_run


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
def validate(net, loader, dev, progress="auto"):
    net.eval()
    count = 0
    running = 0.
    with phase("  Val  ", len(loader), progress) as update:
        for i, (x, y) in enumerate(loader, 1):
            pred = (net(x.to(dev)).argmax(1).cpu() == 1) & (y != 255)
            gt = y == 1
            union = (pred | gt).sum((1, 2))
            hits = (pred & gt).sum((1, 2))
            batch_scores = torch.where(union > 0, hits / union, 1.).tolist()
            running += sum(batch_scores)
            count += len(batch_scores)
            update(i, f"IoU {running/count:.2%}")
    return running / count


def train(data, out, cfg, progress="auto"):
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
    amp = dev.type == "cuda" and cfg["amp"]
    hardware = torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev)
    show_run(cfg, hardware, amp, len(train_set), len(val_set), out)
    base = SegformerForSemanticSegmentation.from_pretrained(
        cfg["model"], num_labels=2, id2label={0: "background", 1: "product"},
        label2id={"background": 0, "product": 1})
    net = Segmenter(base).to(dev)
    optimizer = torch.optim.AdamW([
        {"params": base.segformer.parameters(), "lr": cfg["encoder_lr"]},
        {"params": base.decode_head.parameters(), "lr": cfg["decoder_lr"]},
    ], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    acc = cfg["accumulate"]
    best, best_epoch, stale = -1., 0, 0
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    for epoch in range(1, cfg["epochs"]+1):
        epoch_start = perf_counter()
        print(f"\n  Epoch {epoch:03d}/{cfg['epochs']:03d}  " + "-" * 48, flush=True)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        net.train()
        total = 0.
        optimizer.zero_grad(set_to_none=True)
        with phase("  Train", len(loader), progress) as update:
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
                update(i+1, f"Loss {total/(i+1):.5f}")
        score = validate(net, valid, dev, progress)
        improved = score > best
        for tag in (["last", "best"] if improved else ["last"]):
            base.save_pretrained(out / tag)
            (out / tag / "pipeline.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if improved:
            best, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        now = perf_counter()
        peak = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None
        row = {"epoch": epoch, "loss": total/len(loader), "val_mean_iou": score,
               "seconds": round(now - epoch_start, 3), "peak_gpu_gib": peak,
               "best_epoch": best_epoch, "best_val_mean_iou": best, "stale": stale}
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(row), file=f)
        stop = stale >= cfg["patience"]
        remaining = 0 if stop else (now-started) / epoch * (cfg["epochs"]-epoch)
        show_epoch(row, cfg["patience"], remaining)
        if stop:
            break
    status = "触发早停" if stop else "训练完成"
    print(f"\n{'=' * 68}\n  {status}   |   {epoch} 轮   |   总用时 {duration(perf_counter()-started)}"
          f"\n  最佳验证 IoU {best:.2%} (第 {best_epoch} 轮)   |   权重 {out / 'best'}"
          f"\n  训练记录  {out / 'history.jsonl'}\n{'=' * 68}", flush=True)
    return {"best_val_mean_iou": best, "weights": str(out / "best")}
