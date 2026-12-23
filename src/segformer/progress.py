"""One live line per phase, or occasional plain lines for redirected logs."""
import sys
from contextlib import contextmanager
from time import perf_counter

from tqdm import tqdm


def duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def show_run(cfg, device, amp, train_size, val_size, out):
    print(
        f"\n{'=' * 68}\n"
        f"  SegFormer  |  {cfg['model']}  |  {cfg['size']} x {cfg['size']}\n"
        f"{'=' * 68}\n"
        f"  设备      {device}   |   AMP {'ON' if amp else 'OFF'}\n"
        f"  数据      训练 {train_size} 张   |   验证 {val_size} 张\n"
        f"  计划      {cfg['epochs']} 轮   |   Batch {cfg['batch']}   |   梯度累积 {cfg['accumulate']} 步\n"
        f"  学习率    编码器 {cfg['encoder_lr']:.2g}   |   解码器 {cfg['decoder_lr']:.2g}\n"
        f"  输出      {out}\n"
        f"{'-' * 68}\n"
        "  正在加载模型与预训练权重…", flush=True,
    )


@contextmanager
def phase(name, total, mode):
    """Advance after each completed batch, including the final partial batch."""
    live = mode == "always" or (mode == "auto" and sys.stdout.isatty())
    started = perf_counter()
    with tqdm(total=total, file=sys.stdout, desc=name, disable=not live,
              dynamic_ncols=True, mininterval=.2, miniters=1,
              bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}"
                         "{postfix} [{elapsed}<{remaining}, {rate_fmt}]") as bar:
        def update(done, metric):
            if live:
                bar.set_postfix_str(metric, refresh=False)
                bar.update()
            elif mode != "off" and done * 4 // total != (done - 1) * 4 // total:
                eta = (perf_counter() - started) * (total - done) / done
                print(f"{name} {done/total:4.0%}  {done}/{total}  {metric}  ETA {duration(eta)}",
                      flush=True)

        yield update


def show_epoch(row, patience, remaining):
    best, best_epoch = row["best_val_mean_iou"], row["best_epoch"]
    status = ("已更新最佳权重" if row["epoch"] == best_epoch
              else f"连续未提升 {row['stale']}/{patience}")
    memory = row["peak_gpu_gib"]
    peak = f"  |  峰值显存 {memory:.2f} GiB" if memory is not None else ""
    eta = f"  |  预计剩余 {duration(remaining)}" if remaining > 0 else ""
    label = "初始权重基线" if row["epoch"] == 0 else f"Loss {row['loss']:.5f}"
    if "val_score" in row:
        print(f"  {label}  |  验证 IoU {row['val_mean_iou']:.3%}  |  召回 {row['val_recall']:.3%}"
              f"  |  超容差 {row['val_overflow_images']} 张 / {row['val_overflow_pixels']} 像素",
              flush=True)
        label, best = f"容差 Tversky {row['val_score']:.4%}", row["best_score"]
    else:
        label += f"  |  验证 IoU {row['val_mean_iou']:.2%}"
    print(
        f"  {label}"
        f"  |  最佳 {best:.2%} (第 {best_epoch} 轮)\n"
        f"  {status}  |  用时 {duration(row['seconds'])}{peak}{eta}",
        flush=True,
    )
