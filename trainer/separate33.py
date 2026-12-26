"""GPU-only separation. TorchAudio v2.8.0 HDemucs, see TORCHAUDIO-LICENSE.txt."""

import hashlib
import wave
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from ._hdemucs import hdemucs_high

RATE = 44100
ROLES = ["drums", "bass", "other", "vocals"]
WEIGHTS = Path("runs/hdemucs_high_trained.pt")
SHA = "a004b2790d73ffeaa535db458a1a79b539dfdbafbccc31f275d07e632ebd7816"


def network():
    if not torch.cuda.is_available():
        raise RuntimeError("Для разделения нужна CUDA")
    with WEIGHTS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Проверьте веса HDemucs")
    model = hdemucs_high(sources=ROLES)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval().cuda()


def read_window(src, start, end):
    ratio = src.getframerate() / RATE
    left = int(start * ratio)
    right = min(src.getnframes(), int(end * ratio) + 2)
    src.setpos(left)
    samples = np.frombuffer(src.readframes(right - left), "<i2").reshape(-1, src.getnchannels())
    if len(samples) != right - left:
        raise ValueError("Неполный WAV")
    grid = np.arange(start, end) * ratio - left
    return (
        np.stack([np.interp(grid, np.arange(len(samples)), c) for c in samples.T]).astype("f")
        / 32768
    )


@torch.inference_mode()
def separate(model, source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(p.name != "owner" for p in dest.iterdir()):
        raise FileExistsError(dest)
    with ExitStack() as stack:
        src = stack.enter_context(wave.open(str(source), "rb"))
        total = round(src.getnframes() * RATE / src.getframerate())
        if (
            src.getsampwidth() != 2
            or src.getnchannels() not in (1, 2)
            or not 16000 <= src.getframerate() <= 192000
            or not 4 * RATE <= total <= 3600 * RATE
        ):
            raise ValueError("WAV PCM16, моно или стерео, 16–192 кГц, от 4 секунд до часа")
        outputs = []
        for role in ROLES:
            w = stack.enter_context(wave.open(str(dest / (role + ".wav")), "wb"))
            w.setparams((2, 2, RATE, 0, "NONE", ""))
            outputs.append(w)
        # Context on either side and a linear crossfade between overlapping estimates.
        step = RATE * 5
        fade = RATE // 2
        prev = None
        for start in range(0, total, step):
            end = min(total, start + step)
            left = max(start - RATE, 0)
            right = min(end + fade + RATE, total)
            x = torch.as_tensor(read_window(src, left, right), device="cuda").expand(2, -1)
            avg = x.mean()
            std = x.std().clamp_min(1e-5)
            padded = torch.nn.functional.pad((x - avg) / std, (0, max(0, 4 * RATE - x.shape[-1])))
            y = model(padded[None])[0] * std + avg / 4
            y = y[:, :, : x.shape[-1]]
            y += (x - y.sum(0)) / 4
            y = y[:, :, start - left : end + fade - left].cpu().numpy()
            if prev is not None:
                n = prev.shape[-1]
                y[:, :, :n] = prev + (y[:, :, :n] - prev) * np.linspace(0, 1, n, dtype="f")
            prev = y[:, :, end - start :].copy()
            for output, track in zip(outputs, y, strict=True):
                output.writeframesraw(
                    np.clip(np.rint(track[:, : end - start].T * 32768), -32768, 32767)
                    .astype("<i2")
                    .tobytes()
                )
            print(
                f"HDemucs {end / total:.0%} · {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB",
                flush=True,
            )
