"""Bard Small AR baseline. A valid all-zero event separates context from answer."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .tokens import FIELDS, VOCAB

OUTPUTS = tuple(k for k in FIELDS if k not in ("bpm", "numerator", "denominator"))


@dataclass(frozen=True)
class Config:
    width: int = 384
    layers: int = 8
    heads: int = 6
    length: int = 2048
    dropout: float = 0.1


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h = c.heads
        self.d = c.width // c.heads
        self.qkv = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, 3 * c.width))
        self.out = nn.Linear(c.width, c.width)
        self.ff = nn.Sequential(
            nn.LayerNorm(c.width),
            nn.Linear(c.width, 4 * c.width),
            nn.GELU(),
            nn.Linear(4 * c.width, c.width),
        )
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, past=None, bias=None):
        b, n, w = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.h, self.d).permute(2, 0, 3, 1, 4).unbind()
        delta = None
        if past is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            delta = torch.stack((k, v))
            keys = torch.cat((past[0], k), dim=2)
            values = torch.cat((past[1], v), dim=2)
            weights = torch.softmax((q @ keys.transpose(-1, -2)) * (self.d**-0.5) + bias, dim=-1)
            y = weights @ values
        x = x + self.drop(self.out(y.transpose(1, 2).reshape(b, n, w)))
        return x + self.drop(self.ff(x)), delta


class BardSmall(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.config = c
        self.fields = nn.ModuleList(nn.Embedding(n, c.width, padding_idx=0) for n in VOCAB.values())
        self.position = nn.Embedding(c.length, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width, sum(VOCAB[f] for f in OUTPUTS))

    def embed(self, rows, position):
        return (
            self.position(position)
            + sum(table(rows[:, :, i]) for i, table in enumerate(self.fields)) * 0.35
        )

    def forward(self, rows):
        x = self.embed(rows, torch.arange(rows.shape[1], device=rows.device))
        for block in self.blocks:
            x, _ = block(x)
        return self.head(self.norm(x))


class Step(nn.Module):
    """Caller writes the returned K/V slice into cache at position after each call."""

    def __init__(self, model, capacity):
        super().__init__()
        if not 1 <= capacity <= model.config.length:
            raise ValueError("Invalid cache capacity")
        self.model = model
        self.register_buffer("slots", torch.arange(capacity, dtype=torch.int32))

    def empty(self):
        c = self.model.config
        return torch.zeros(c.layers, 2, 1, c.heads, len(self.slots), c.width // c.heads)

    def forward(self, event, position, cache):
        x = self.model.embed(event, position)
        bias = torch.cat(((self.slots >= position).float() * -1e9, position.float() * 0))
        slices = []
        for i, block in enumerate(self.model.blocks):
            x, delta = block(x, cache[i], bias)
            slices.append(delta)
        return self.model.head(self.model.norm(x)), torch.stack(slices)


def pack(samples, device, length):
    # Right-pad after the full sequence. Causality prevents attention to padding.
    n = max(len(s["context"]) + len(s["target"]) for s in samples)
    if n > length:
        raise ValueError("Window exceeds model context")
    x = torch.zeros(len(samples), n, len(FIELDS), dtype=torch.long)
    y = torch.zeros_like(x)
    for i, s in enumerate(samples):
        split = len(s["context"])
        target = torch.tensor(s["target"])
        x[i, :split] = torch.tensor(s["context"])
        x[i, split + 1 : split + len(target)] = target[:-1]
        y[i, split : split + len(target)] = target
    return x.to(device), y.to(device)


def objective(logits, y):
    losses = []
    for name, part in zip(OUTPUTS, logits.split([VOCAB[k] for k in OUTPUTS], dim=-1)):
        target = y[:, :, FIELDS.index(name)].flatten()
        if name != "kind":
            target = target * (y[:, :, 0].flatten() == 2)
        loss = F.cross_entropy(part.flatten(0, 1), target, ignore_index=0, reduction="sum")
        losses.append(loss / target.count_nonzero().clamp_min(1))
    return torch.stack(losses).mean()
