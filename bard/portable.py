"""Portable Composer heads. Fixed-size float data only, no user-supplied pickle."""

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import torch

BASE = Path("runs/composer-v4.pt")
MAGIC = b"BARDSTYLE01"


def heads(state):
    return sorted(k for k in state["weights"] if k.startswith("heads."))


def pack(model, dest, base=BASE):
    state = torch.load(base, map_location="cpu", weights_only=True)
    source = torch.load(model, map_location="cpu", weights_only=True)
    original = state["weights"]
    trained = source["weights"]
    if (
        state["version"] != source["version"]
        or original.keys() != trained.keys()
        or any(
            not torch.equal(w, trained[k])
            for k, w in original.items()
            if not k.startswith("heads.")
        )
    ):
        raise ValueError("Выберите адаптер или смесь на основе штатного Composer v4.")
    raw = bytearray(MAGIC + hashlib.sha256(base.read_bytes()).digest())
    for k in heads(state):
        value = trained[k]
        if (
            value.shape != original[k].shape
            or value.dtype != torch.float32
            or not torch.isfinite(value).all()
            or value.abs().max() > 100
        ):
            raise ValueError("Проверьте параметры Composer.")
        raw.extend(value.contiguous().numpy().astype("<f4").tobytes())
    raw.extend(hashlib.sha256(raw).digest())
    dest.write_bytes(raw)


def install(file, library, base=BASE):
    active = library / "active.json"
    items = json.loads(active.read_text(encoding="utf8")) if active.exists() else {}
    if file is not None:
        state = torch.load(base, map_location="cpu", weights_only=True)
        header = MAGIC + hashlib.sha256(base.read_bytes()).digest()
        size = len(header) + 32 + sum(state["weights"][k].numel() * 4 for k in heads(state))
        with file.open("rb") as f:
            raw = f.read(size + 1)
        if (
            len(raw) != size
            or not raw.startswith(header)
            or hashlib.sha256(raw[:-32]).digest() != raw[-32:]
        ):
            raise ValueError("Стиль повреждён или предназначен для другой версии Composer.")
        pos = len(header)
        for k in heads(state):
            w = state["weights"][k]
            end = pos + w.numel() * 4
            value = torch.frombuffer(bytearray(raw[pos:end]), dtype=torch.float32).reshape_as(w)
            if not torch.isfinite(value).all() or value.abs().max() > 100:
                raise ValueError("Недопустимые параметры стиля.")
            w.copy_(value)
            pos = end
        library.mkdir(exist_ok=True, parents=True)
        items["composer"] = f"composer-{uuid4().hex}.pt"
        torch.save(state, library / items["composer"])
        (library / items["composer"]).with_suffix(".json").write_text(
            json.dumps({"name": file.stem})
        )
    else:
        if "composer" not in items:
            return
        del items["composer"]
    temp = library / (uuid4().hex + ".tmp")
    temp.write_text(json.dumps(items), encoding="utf8")
    temp.replace(active)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("file", nargs="?", type=Path)
    args = parser.parse_args()
    install(args.file, args.library)
