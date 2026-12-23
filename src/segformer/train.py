"""Fine-tuning entry point, only called by the explicit train subcommand."""
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import SegformerForSemanticSegmentation

from .boundary import boundary_loss, boundary_maps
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
        self.boundary = cfg.get("boundary")
        if self.boundary:
            self.shapes = [r.get("shape") for r in meta["rows"]]
            if not all(isinstance(s, list) and len(s) == 2 and
                       all(type(n) is int and n > 0 for n in s) for s in self.shapes):
                raise ValueError(f"{root}: V2 需要原图尺寸 shape，请重新 prepare")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        x = read(self.root / "images" / name)
        y = read(self.root / "masks" / name)
        pair = torch.from_numpy(tensor(x)), torch.from_numpy(y).long()
        if not self.boundary:
            return pair
        weights, beyond = boundary_maps(y, self.shapes[idx], self.boundary)
        return *pair, torch.from_numpy(weights), torch.from_numpy(beyond)


def loss(logits, target):
    ce = F.cross_entropy(logits, target, ignore_index=255)
    prob = logits.softmax(1)[:, 1] * (target != 255)
    fg = target == 1
    intersection = (prob * fg).sum((1, 2))
    dice = (2*intersection + 1) / (prob.sum((1, 2)) + fg.sum((1, 2)) + 1)
    return ce + 1 - dice.mean()


@torch.inference_mode()
def validate(net, loader, dev, progress="auto", boundary=None):
    net.eval()
    count = 0
    running = 0.
    total_score = 0.
    tp = fn = overflow = leaking = 0
    with phase("  Val  ", len(loader), progress) as update:
        for i, batch in enumerate(loader, 1):
            x, y = batch[:2]
            pred = (net(x.to(dev)).argmax(1).cpu() == 1) & (y != 255)
            gt = y == 1
            union = (pred | gt).sum((1, 2))
            hits = (pred & gt).sum((1, 2))
            batch_scores = torch.where(union > 0, hits / union, 1.).tolist()
            running += sum(batch_scores)
            count += len(batch_scores)
            if boundary:
                # Only the outer tolerance band is exempt. Every missed label counts.
                beyond = batch[3]
                fp = (pred & beyond).sum((1, 2))
                misses = (~pred & gt).sum((1, 2))
                alpha = boundary["fp"]
                denom = hits + alpha * fp + (1 - alpha) * misses
                total_score += torch.where(denom > 0, hits / denom, 1.).sum().item()
                tp += hits.sum().item()
                fn += misses.sum().item()
                overflow += fp.sum().item()
                leaking += (fp > 0).sum().item()
            update(i, f"IoU {running/count:.2%}")
    if boundary:
        return dict(val_mean_iou=running/count, val_score=total_score/count,
                    val_recall=tp/(tp+fn) if tp+fn else 1.,
                    val_overflow_pixels=overflow, val_overflow_images=leaking)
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
    boundary = cfg.get("boundary")
    if boundary and not Path(cfg["model"]).is_dir():
        raise FileNotFoundError(f"请将 V2 的 model 指向本地二分类 best 目录: {cfg['model']}")
    loader = DataLoader(train_set, batch_size=cfg["batch"], shuffle=True)
    valid = DataLoader(val_set, batch_size=1)
    amp = dev.type == "cuda" and cfg["amp"]
    hardware = torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev)
    show_run(cfg, hardware, amp, len(train_set), len(val_set), out)
    base = SegformerForSemanticSegmentation.from_pretrained(
        cfg["model"], local_files_only=bool(boundary), num_labels=2, id2label={0: "background", 1: "product"},
        label2id={"background": 0, "product": 1})
    net = Segmenter(base).to(dev)
    optimizer = torch.optim.AdamW([
        {"params": base.segformer.parameters(), "lr": cfg["encoder_lr"]},
        {"params": base.decode_head.parameters(), "lr": cfg["decoder_lr"]},
    ], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_epoch, stale = (-1., -1.), 0, 0
    out.mkdir(parents=True, exist_ok=False)
    started = train_started = perf_counter()
    for epoch in range(0 if boundary else 1, cfg["epochs"]+1):
        epoch_start = perf_counter()
        print(f"\n  Epoch {epoch:03d}/{cfg['epochs']:03d}  " + "-" * 48, flush=True)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        avg_loss = None
        if epoch:
            avg_loss = _train_epoch(net, loader, dev, optimizer, scaler, cfg, progress, epoch)
        metrics = validate(net, valid, dev, progress, boundary)
        if not boundary:
            metrics = {"val_mean_iou": metrics}
        iou = metrics["val_mean_iou"]
        rank = (metrics.get("val_score", iou), iou)
        improved = rank > best
        tags = ["last"] if epoch else []
        if improved:
            tags.append("best")
        for tag in tags:
            base.save_pretrained(out / tag)
            (out / tag / "pipeline.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if improved:
            best, best_epoch, stale = rank, epoch, 0
        else:
            stale += 1
        now = perf_counter()
        peak = torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None
        row = {"epoch": epoch, "loss": avg_loss, **metrics,
               "seconds": round(now - epoch_start, 3), "peak_gpu_gib": peak,
               "best_epoch": best_epoch, "best_val_mean_iou": best[1], "stale": stale}
        if boundary:
            row["best_score"] = best[0]
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(row), file=f)
        stop = stale >= cfg["patience"]
        if not epoch:
            train_started = now
        remaining = 0 if stop or not epoch else (now-train_started) / epoch * (cfg["epochs"]-epoch)
        show_epoch(row, cfg["patience"], remaining)
        if stop:
            break
    status = "触发早停" if stop else "训练完成"
    print(f"\n{'=' * 68}\n  {status}   |   {epoch} 轮   |   总用时 {duration(perf_counter()-started)}"
          f"\n  所选权重 IoU {best[1]:.2%} (第 {best_epoch} 轮)   |   权重 {out / 'best'}"
          f"\n  训练记录  {out / 'history.jsonl'}\n{'=' * 68}", flush=True)
    return {"best_val_mean_iou": best[1], "weights": str(out / "best")}


def _train_epoch(net, loader, dev, optimizer, scaler, cfg, progress, epoch):
    acc, boundary = cfg["accumulate"], cfg.get("boundary")
    amp = dev.type == "cuda" and cfg["amp"]
    net.train()
    total = 0.
    optimizer.zero_grad(set_to_none=True)
    with phase("  Train", len(loader), progress) as update:
        for i, batch in enumerate(loader):
            x, y = batch[:2]
            with torch.autocast("cuda", enabled=amp):
                logits = net(x.to(dev))
            if boundary:
                value = boundary_loss(logits, y.to(dev), batch[2].to(dev), boundary)
            else:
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
    return total/len(loader)
