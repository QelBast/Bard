"""Local Composer adapter search against a reference MIDI. No publication here."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch

from bard.composer import Composer, loss
from bard.composer_data import SOURCES

from .adapt import extract
from .adapter import _apply, fingerprint


@torch.inference_mode()
def fit(reference, styles, amount, base=Path("runs/composer-v4.pt")):
    if not 2 <= len(styles) <= 4 or not 0 < amount <= 1:
        raise ValueError("Выберите 2–4 адаптера и ненулевую силу смеси.")
    torch.set_num_threads(2)
    _, windows, _ = extract(reference)
    ids = np.linspace(0, len(windows) - 1, min(12, len(windows)), dtype=int)
    data, mask = map(np.stack, zip(*(windows[i] for i in ids)))
    x = torch.tensor(data).repeat(len(SOURCES), 1, 1)
    x[:, :, 3] = torch.arange(len(SOURCES)).repeat_interleave(len(ids))[:, None]
    mask = torch.tensor(mask).repeat(len(SOURCES), 1, 1)
    weights = torch.load(base, map_location="cpu", weights_only=True)["weights"]
    model = Composer().eval()
    model.load_state_dict(weights)
    heads = {k: v for k, v in weights.items() if k.startswith("heads.")}
    signature = fingerprint(base)
    deltas = []
    for path in styles:
        changes = {k: torch.zeros_like(v) for k, v in heads.items()}
        _apply({"weights": changes}, signature, path, amount)
        deltas.append(changes)

    def score(ratios):
        for key, w in model.named_parameters():
            if key in heads:
                w.copy_(heads[key])
                for d, r in zip(deltas, ratios, strict=True):
                    w.add_(d[key], alpha=r / 100)
        return loss(model, x)[mask].mean().item()

    n = len(styles)
    equal = [100 // n] * n
    equal[0] += 100 - sum(equal)
    initial = score(equal)
    best, values = initial, equal
    tested = 1
    for comb in product(range(0, 101, 10), repeat=n - 1):
        if sum(comb) > 100:
            continue
        ratios = [*comb, 100 - sum(comb)]
        if ratios == equal:
            continue
        tested += 1
        error = score(ratios)
        if error < best - 1e-7:
            best, values = error, ratios
    return dict(weights=values, before=initial, after=best, tested=tested, windows=len(ids))


if __name__ == "__main__":
    try:
        result = fit(Path(sys.argv[1]), list(map(Path, sys.argv[3:])), float(sys.argv[2]))
    except Exception as exc:
        result = {"error": str(exc)}
    print(json.dumps(result))
