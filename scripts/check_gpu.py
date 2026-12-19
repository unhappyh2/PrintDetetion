"""Run a small, deterministic PyTorch GPU check without downloading weights."""
import argparse
import sys


def check_math(torch, device):
    # Small integers keep results exactly representable, including with TF32.
    x = torch.arange(64, dtype=torch.float32, device=device).reshape(8, 8) % 4
    x.requires_grad_()
    gram = x @ x.T
    conv = torch.nn.functional.conv2d(
        x[None, None], torch.ones(1, 1, 3, 3, device=device)
    )
    (gram.sum() + conv.sum()).backward()
    if any(t.device != device for t in (gram, conv, x.grad)):
        raise RuntimeError("运算结果或梯度未保留在指定设备上")

    # Each row is [0,1,2,3,0,1,2,3]. Check GPU results against analytic values.
    torch.testing.assert_close(gram.detach().cpu(), torch.full((8, 8), 28.0))
    expected = torch.tensor([9., 18., 15., 12., 9., 18.]).expand(1, 1, 6, 6)
    torch.testing.assert_close(conv.detach().cpu(), expected)
    counts = torch.tensor([1., 2., 3., 3., 3., 3., 2., 1.])
    grad = 16 * torch.tensor([0., 1., 2., 3.] * 2) + counts.outer(counts)
    torch.testing.assert_close(x.grad.cpu(), grad)


def main(argv=None):
    parser = argparse.ArgumentParser(description="验证 PyTorch GPU，默认使用 CUDA，不回退到 CPU")
    parser.add_argument("--device", default="cuda:0", help="cuda、cuda:0、cuda:1 或 mps")
    args = parser.parse_args(argv)
    print(f"Python {sys.version.split()[0]}  {sys.executable}", flush=True)
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"[FAIL] PyTorch 加载失败，请检查虚拟环境并运行 uv sync --locked。{exc}", file=sys.stderr)
        return 1

    print(f"PyTorch {torch.__version__}  CUDA build {torch.version.cuda or 'N/A'}")
    try:
        if args.device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("当前环境无法使用 Apple MPS")
            device = torch.device("mps:0")
        else:
            device = torch.device(args.device)
            if device.type != "cuda":
                parser.error("仅支持 cuda、cuda:N 或 mps")
            if not torch.version.cuda:
                raise RuntimeError("安装的 PyTorch 不含 CUDA。Windows 请检查 CUDA 版依赖，Mac 可指定 --device mps")
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA 不可用，请检查 nvidia-smi、驱动和 CUDA_VISIBLE_DEVICES")
            index = device.index if device.index is not None else 0
            count = torch.cuda.device_count()
            if index >= count:
                raise RuntimeError(f"仅检测到 {count} 个可见 GPU，无法选择 cuda:{index}")
            device = torch.device("cuda", index)
            props = torch.cuda.get_device_properties(device)
            print(f"{device}  {props.name}  {props.total_memory / 2**30:.2f} GiB  "
                  f"SM {props.major}.{props.minor}  cuDNN {torch.backends.cudnn.version()}")
        check_math(torch, device)
    except (AssertionError, RuntimeError, ValueError, OSError) as exc:
        sys.stdout.flush()
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    print(f"[PASS] {device} 矩阵乘法、卷积、反向传播及数值校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
