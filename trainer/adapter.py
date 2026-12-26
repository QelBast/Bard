"""Standalone additive Composer heads, tied to one exact base checkpoint."""

import hashlib
from pathlib import Path


def fingerprint(base):
    with Path(base).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(base, trained, dest):
    import torch

    original = torch.load(base, map_location="cpu", weights_only=True)
    current = torch.load(trained, map_location="cpu", weights_only=True)
    delta = {}
    for name, w in current["weights"].items():
        if torch.equal(w, original["weights"][name]):
            continue
        if not name.startswith("heads."):
            raise ValueError("Изменилась основа Composer.")
        delta[name] = w - original["weights"][name]
    if not delta:
        raise ValueError("Обучение не изменило веса.")
    torch.save(dict(format="bard-style-1", base=fingerprint(base), delta=delta), dest)


def merge(base, adapter, amount, dest):
    blend(base, [(adapter, 1)], amount, dest)


def blend(base, styles, amount, dest):
    import math

    import torch

    if not 0 <= amount <= 1 or Path(dest).exists() or not 1 <= len(styles) <= 4:
        raise ValueError("Проверьте силу стиля, число адаптеров и путь результата.")
    if any(not math.isfinite(x) or not 0 <= x <= 100 for _, x in styles):
        raise ValueError("Укажите веса от 0 до 100.")
    total = sum(x for _, x in styles)
    if total <= 0:
        raise ValueError("Задайте вес хотя бы одного стиля.")
    state = torch.load(base, map_location="cpu", weights_only=True)
    signature = fingerprint(base)
    for adapter, weight in styles:
        _apply(state, signature, adapter, amount * weight / total)
    torch.save(state, dest)


def _apply(state, signature, adapter, amount):
    import torch

    style = torch.load(adapter, map_location="cpu", weights_only=True)
    if (
        style.get("format") != "bard-style-1"
        or style.get("base") != signature
        or not style.get("delta")
    ):
        raise ValueError("Адаптер несовместим с этой базой Composer.")
    for name, d in style["delta"].items():
        w = state["weights"].get(name)
        if (
            not name.startswith("heads.")
            or w is None
            or w.shape != d.shape
            or w.dtype != d.dtype
            or not torch.isfinite(d).all()
        ):
            raise ValueError("Повреждены параметры стиля.")
        w.add_(d, alpha=amount)
        if not torch.isfinite(w).all():
            raise ValueError("Недопустимые веса.")
