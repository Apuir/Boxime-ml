"""Word-level BoximeLM with a tied embedding and fixed-capacity decode state."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


P_MAX = 128


@dataclass(frozen=True)
class Config:
    vocab_size: int = 32768
    dim: int = 384
    layers: int = 8
    heads: int = 6
    kv_heads: int = 2
    hidden: int = 1024

    def __post_init__(self):
        if self.dim % (2 * self.heads) or self.heads % self.kv_heads:
            raise ValueError("RoPE requires even head width and GQA requires whole groups")

    @property
    def width(self):
        return self.dim // self.heads


def fake_quant(x, bits):
    """Symmetric per-tensor rounding with a straight-through gradient."""
    limit = (1 << (bits - 1)) - 1
    with torch.no_grad():
        value = x.float()
        scale = value.abs().amax().clamp_min(1e-7) / limit
        snapped = (value / scale).round().clamp(-limit, limit) * scale
    return x + (snapped.to(x.dtype) - x).detach()


def project(x, weight, bits):
    if bits:
        x, weight = fake_quant(x, bits), fake_quant(weight, 8)
    return F.linear(x, weight)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)


def rotate(x, cos, sin, half):
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


def update_cache(old, new, writes, keep):
    # Each slot is written at most once. Fixed-size products avoid ScatterND.
    return old * keep + torch.matmul(writes, new)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, kv = cfg.dim, cfg.kv_heads * cfg.width
        self.pre, self.post = RMSNorm(d), RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv, bias=False)
        self.v = nn.Linear(d, kv, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, cfg.hidden, bias=False)
        self.up = nn.Linear(d, cfg.hidden, bias=False)
        self.down = nn.Linear(cfg.hidden, d, bias=False)

    def forward(self, x, rope, mask, past, slot_map, bits):
        c = self.cfg
        batch, seq, _ = x.shape
        grouped = seq * (c.heads // c.kv_heads)
        y = self.pre(x)

        def heads(layer, n):
            return project(y, layer.weight, bits).reshape(batch, seq, n, c.width).transpose(1, 2)

        q = rotate(heads(self.q, c.heads), *rope, c.width // 2)
        k = rotate(heads(self.k, c.kv_heads), *rope, c.width // 2)
        v = heads(self.v, c.kv_heads)
        if past is not None:
            k = update_cache(past[0], k, *slot_map)
            v = update_cache(past[1], v, *slot_map)
        # Fold query groups into the row dimension to avoid tiling K and V.
        q = q.reshape(batch, c.kv_heads, grouped, c.width)
        scores = torch.matmul(q, k.transpose(-1, -2)) * (c.width ** -0.5)
        cols = P_MAX if past is not None else seq
        scores = scores.reshape(batch, c.heads, seq, cols) + mask
        probs = F.softmax(scores, dim=-1).reshape(batch, c.kv_heads, grouped, cols)
        z = torch.matmul(probs, v).reshape(batch, c.heads, seq, c.width)
        z = z.transpose(1, 2).reshape(batch, seq, c.dim)
        x = x + project(z, self.out.weight, bits)
        y = self.post(x)
        hidden = F.silu(project(y, self.gate.weight, bits)) * project(y, self.up.weight, bits)
        return x + project(hidden, self.down.weight, bits), k, v


class BoximeLM(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.qat_bits = 0
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.dim)
        freq = 10000.0 ** (-torch.arange(0, cfg.width, 2).float() / cfg.width)
        phase = torch.outer(torch.arange(P_MAX).float(), freq).repeat(1, 2)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.register_buffer("slots", torch.eye(P_MAX), persistent=False)

    def empty_cache(self, batch=1):
        shape = (batch, self.cfg.kv_heads, P_MAX, self.cfg.width)
        return tuple(self.embed.weight.new_zeros(shape) for _ in range(2 * self.cfg.layers))

    def forward(self, input_ids, position_ids, attention_mask, *cache):
        bits = self.qat_bits
        weight = self.embed.weight
        if bits:
            weight = fake_quant(weight, 8)
        x = F.embedding(input_ids, weight)
        rope = tuple(F.embedding(position_ids, table).unsqueeze(1) for table in (self.cos, self.sin))
        slot_map = None
        if cache:
            if len(cache) != 2 * self.cfg.layers:
                raise ValueError("Expected a key and value cache per layer")
            writes = F.embedding(position_ids, self.slots).unsqueeze(1).transpose(2, 3)
            slot_map = (writes, 1.0 - writes.sum(-1, keepdim=True))
        present = []
        for i, block in enumerate(self.blocks):
            past = cache[2 * i:2 * i + 2] if cache else None
            x, k, v = block(x, rope, attention_mask, past, slot_map, bits)
            if cache:
                present.extend((k, v))
        x = self.norm(x)
        logits = F.linear(fake_quant(x, bits) if bits else x, weight)
        return (logits, *present)


def inputs(ids, start=0, *, cached=True):
    """Contiguous positions, with all slots before start valid."""
    batch, seq = ids.shape
    if not 0 <= start <= P_MAX - seq or (start and not cached):
        raise ValueError("Re-prefill when the cache window is full")
    pos = torch.arange(start, start + seq, device=ids.device, dtype=torch.int32)
    columns = torch.arange(P_MAX if cached else seq, device=ids.device)
    mask = (columns[None, :] > pos[:, None]).float() * -100.0
    return ids, pos.expand(batch, seq), mask[None, None].expand(batch, 1, seq, -1)
