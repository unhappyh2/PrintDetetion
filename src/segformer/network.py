"""SegFormer for a single foreground class. No network access during inference."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerForSemanticSegmentation


class Attention(nn.Module):
    """Reuse the HF projections with PyTorch SDPA to limit CUDA attention memory."""
    def __init__(self, layer):
        super().__init__()
        self.heads = layer.num_attention_heads
        self.dim = layer.attention_head_size
        self.query, self.key, self.value = layer.query, layer.key, layer.value
        self.sr_ratio = layer.sr_ratio
        if self.sr_ratio > 1:
            self.sr, self.layer_norm = layer.sr, layer.layer_norm
        self.dropout = layer.dropout

    def forward(self, hidden_states, height, width, output_attentions=False):
        if output_attentions:
            raise ValueError("SDPA 不输出注意力矩阵")
        batch, length, channels = hidden_states.shape

        def heads(t):
            return t.reshape(batch, -1, self.heads, self.dim).transpose(1, 2)

        q = heads(self.query(hidden_states))
        kv = hidden_states
        if self.sr_ratio > 1:
            spatial = kv.transpose(1, 2).reshape(batch, channels, height, width)
            kv = self.layer_norm(self.sr(spatial).flatten(2).transpose(1, 2))
        y = F.scaled_dot_product_attention(q, heads(self.key(kv)), heads(self.value(kv)),
                                           dropout_p=self.dropout.p if self.training else 0.)
        return (y.transpose(1, 2).reshape(batch, length, channels),)


class Segmenter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        for stage in model.segformer.encoder.block:
            for layer in stage:
                layer.attention.self = Attention(layer.attention.self)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        logits = self.model(pixel_values=(x-self.mean)/self.std).logits
        return F.interpolate(logits.float(), size=x.shape[-2:], mode="bilinear", align_corners=False)


def device(cfg):
    name = cfg["device"]
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load(weights, cfg):
    weights = Path(weights)
    saved = json.loads((weights / "pipeline.json").read_text(encoding="utf-8"))
    if any(saved[k] != cfg[k] for k in ("size", "fill")):
        raise ValueError("配置的 size/fill 与保存的模型不一致")
    model = SegformerForSemanticSegmentation.from_pretrained(weights, local_files_only=True)
    return Segmenter(model).eval().to(device(cfg))


def export(weights, out, cfg):
    import onnx
    if out.exists() or out.suffix != ".onnx":
        raise ValueError("请提供新的 .onnx 路径")
    model = load(weights, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros((1, 3, cfg["size"], cfg["size"]), device=device(cfg))
    with torch.inference_mode():
        torch.onnx.export(model, (x,), str(out), input_names=["image"], output_names=["logits"],
                          opset_version=17, dynamo=False)
    onnx.checker.check_model(str(out))
    return {"onnx": str(out)}
