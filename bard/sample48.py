"""Original one-shot bank, spectral encoder and local kit selection."""

import json
from pathlib import Path

import numpy as np

from .kits import RATE, ROLES, read_wave
from .trap42 import KEYS

DEFAULT = Path(__file__).with_name("sample48.json")
BANDS = [0, 80, 160, 320, 640, 1280, 2560, 5120, 8000, 12000, 18000, 22051]


def original(g, i, seed):
    """Render a dry, deterministic one-shot. No recordings required."""
    rng = np.random.default_rng(seed + 4800 + g * 113 + i * 17)
    t = np.arange(round(RATE * (0.52, 0.42, 0.21, 0.34)[i])) / RATE
    tau = 2 * np.pi
    speed = (1, 0.75, 1.25, 1.55)[g] * rng.uniform(0.88, 1.12)

    def band(low, high):
        freq = np.fft.rfftfreq(len(t), 1 / RATE)
        y = np.fft.irfft(
            np.fft.rfft(rng.standard_normal(len(t))) * ((freq > low) & (freq < high)), len(t)
        )
        return y / max(y.std(), 1e-8)

    def sweep(hz, drop, decay):
        return np.sin(tau * (hz * t + drop / decay * (1 - np.exp(-decay * t))))

    if i == 0:
        f = (49, 43, 56, 65)[g] * rng.uniform(0.96, 1.04)
        sub = sweep(f, 136, 54) * np.exp(-10 * speed * t)
        slam = sweep(92, 375, 145) * np.exp(-52 * t)
        snap = band(1700, 8300) * np.exp(-360 * t)
        y = np.tanh((1.3 + speed * 0.52) * sub + slam * speed + 0.42 * snap)
    elif i == 1:
        f = (202, 170, 218, 258)[g] * rng.uniform(0.96, 1.04)
        shell = sweep(f, 110, 115) * np.exp(-15 * t) + 0.4 * sweep(f * 1.72, 74, 110) * np.exp(
            -27 * t
        )
        clap = sum(
            (t >= d) * np.exp(-240 * np.maximum(t - d, 0))
            for d in np.array([0, 0.008, 0.016, 0.024]) / speed
        )
        y = np.tanh(
            1.15 * shell
            + band(850, 4500 * speed) * (0.6 * clap + 0.36 * np.exp(-12 * speed * t))
            + 0.2 * band(5900, 13300) * np.exp(-23 * t)
        )
    elif i == 2:
        ring = sum(np.sin(tau * f * t * speed**0.4) for f in (4861, 6247, 8173, 9967))
        y = (0.19 * ring + 0.57 * band(4900 * speed**0.5, 14700)) * np.exp(-t * speed * 44)
    else:
        hz = (580, 413, 721, 996)[g] * rng.uniform(0.96, 1.04)
        y = (
            sweep(hz, 96, 84) + 0.63 * sweep(hz * 1.47, 65, 100) + 0.33 * band(1500, 9300)
        ) * np.exp(-20 * t * speed)
    y *= np.minimum(1, t * 5700) * np.minimum(1, (t[-1] - t) * 350)
    return y / max(abs(y).max(), 1e-8)


def features(y):
    if len(y) < 128 or not np.isfinite(y).all() or abs(y).max() < 1e-7:
        raise ValueError("Тишина или слишком короткий удар")
    y = y / abs(y).max()
    y = y[np.argmax(abs(y) > 0.025) :]
    x = np.zeros(16384)
    x[: min(len(y), len(x))] = y[: len(x)]
    power = abs(np.fft.rfft(x)) ** 2
    bins = np.searchsorted(np.fft.rfftfreq(len(x), 1 / RATE), BANDS)
    energy = np.diff(np.r_[0, power.cumsum()][bins])
    envelope = np.sqrt(np.mean(x.reshape(16, -1) ** 2, axis=1))
    return np.r_[
        np.log1p(500 * energy / max(power.sum(), 1e-9)) / 6, envelope / max(envelope.max(), 1e-9)
    ].astype("f")


def load(path=DEFAULT):
    if path.stat().st_size > 100000:
        raise ValueError("Слишком большой профиль ударных")
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict) or obj.get("format") != "bard.samples/1":
        raise ValueError("Неверный профиль ударных")
    params = [np.asarray(a, dtype="f") for a in obj.get("weights", [])]
    if [a.shape for a in params] != [(48, 27), (48,), (8, 48), (8,)] or any(
        not np.isfinite(a).all() or abs(a).max() > 100 for a in params
    ):
        raise ValueError("Проверьте веса ударных")
    return params


def classify(params, x):
    w, b, v, c = params
    logits = (v @ np.tanh(w @ x + b) + c).reshape(2, 4)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def select(key, folder, seed, model, report):
    import re
    import wave

    from .kits import ALIASES

    params = load(model or DEFAULT)
    genre = KEYS.index(key)
    rng = np.random.default_rng(seed + 4848)
    pools = [[] for _ in ROLES]

    def add(name, y, local, role=None):
        x = features(y)
        roles, styles = classify(params, x)
        nonlocal skipped
        if role is None:
            role = int(roles.argmax())
            if roles[role] < 0.58:
                skipped += 1
                return
        score = float(styles[genre] + 0.35 * roles[role] + rng.uniform(0, 0.08))
        # Keep a bounded shortlist per lane even with a large personal library.
        pool = pools[role]
        pool.append((score + 3 * local, name, y, x, float(roles[role]), float(styles[genre])))
        pool.sort(key=lambda item: item[0], reverse=True)
        del pool[6:]

    skipped = 0
    if folder:
        folder = Path(folder)
        if not folder.is_dir():
            raise ValueError("Папка семплов недоступна")
        files = sorted(
            p
            for p in folder.iterdir()
            if p.suffix.lower() == ".wav" and p.is_file() and not p.is_symlink()
        )
        skipped = max(0, len(files) - 256)
        for path in files[:256]:
            tokens = set(re.findall(r"\w+", path.stem.lower().replace("_", " ")))
            role = next((i for i, a in enumerate(ALIASES) if a & tokens), None)
            try:
                add(path.name, read_wave(path), True, role)
            except (ValueError, EOFError, OSError, wave.Error):
                skipped += 1
    for i, pool in enumerate(pools):
        if pool:
            continue
        for g in range(4):
            for j in range(4):
                add(f"{KEYS[g]} · {ROLES[i]} · {j + 1:02}", original(g, i, 100 + j), False, i)
    # Jointly favour genre fit, similar decay and complementary frequency bands.
    from itertools import product

    def rank(kit):
        spec = np.stack([item[3][:11] for item in kit])
        norm = spec / np.maximum(np.linalg.norm(spec, axis=1, keepdims=True), 1e-6)
        tails = [item[3][13:].mean() for item in kit]
        return (
            sum(item[0] for item in kit)
            - 0.12 * np.triu(norm @ norm.T, 1).sum()
            - 0.5 * np.std(tails)
        )

    chosen = max(product(*pools), key=rank)
    report["samples48"] = dict(
        skipped=skipped,
        custom=bool(model),
        kit={
            role: dict(name=item[1], role_score=round(item[4], 3), genre_score=round(item[5], 3))
            for role, item in zip(ROLES, chosen)
        },
    )
    return [(item[1], item[2]) for item in chosen]
