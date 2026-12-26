"""CPU inference for the four-genre next-bar network."""

import json
from pathlib import Path

import numpy as np

KEYS = ("trap", "dark-trap", "hard-trap", "trap-metal")
SCHEMA = "bard.trap/1"
SIZES = (297, 96, 96, 480)
DEFAULT = Path(__file__).with_name("trap43.bardtrap")


class Layers(list):
    kit = None


def choose_kit(layers, bpm, seed):
    if getattr(layers, "kit", None) is None:
        return None
    w, b, v, c = layers.kit
    x = np.array([(bpm - 140) / 40, 1.0, 1.0, 1.0])
    logits = v @ np.tanh(w @ x + b) + c
    mask = int((logits + np.random.default_rng(seed + 4300).gumbel(size=16)).argmax())
    return [note for i, note in enumerate((37, 39, 40, 46)) if mask & (1 << i)]


def features(key, bar, strong, prev):
    return np.r_[
        np.eye(4)[KEYS.index(key)], np.eye(4)[bar % 4], float(strong), prev.flatten()
    ].astype("f")


def load(path=DEFAULT):
    if path.stat().st_size > 3000000:
        raise ValueError("Слишком большая модель Trap")
    obj = json.loads(path.read_bytes())
    if obj.get("schema") != SCHEMA or obj.get("genres") != list(KEYS):
        raise ValueError("Неверная версия модели Trap")
    layers = Layers()
    if "kit43" in obj:
        params = [np.asarray(t, dtype="f") for t in obj["kit43"]]
        if [v.shape for v in params] != [(32, 4), (32,), (16, 32), (16,)] or any(
            not np.isfinite(v).all() or abs(v).max() > 100 for v in params
        ):
            raise ValueError("Неверные веса ударных")
        layers.kit = params
    for layer, a, b in zip(obj["layers"], SIZES[:-1], SIZES[1:], strict=True):
        w, bias = (np.asarray(v, dtype="f") for v in layer)
        if (
            w.shape != (b, a)
            or bias.shape != (b,)
            or any(not np.isfinite(x).all() or np.abs(x).max() > 100 for x in (w, bias))
        ):
            raise ValueError("Повреждённая модель Trap")
        layers.append((w, bias))
    return layers


def predict(layers, x):
    for j, (w, b) in enumerate(layers):
        x = np.einsum("ij,j->i", w, x) + b
        if j < 2:
            x = np.maximum(0, x)
    return 1 / (1 + np.exp(-np.clip(x[:288], -40, 40))).reshape(6, 48), x[288:].reshape(16, 12)


class Player:
    def __init__(self, layers, key, seed, bpm=140):
        self.kit = choose_kit(layers, bpm, seed + KEYS.index(key))
        self.layers = layers
        self.key = key
        self.rng = np.random.default_rng(seed + 4200)
        self.prev = np.zeros((6, 48))
        self.lines = []

    def bar(self, name, b, returning):
        strong = name in ("Drop", "Chorus")
        probs, tones = predict(self.layers, features(self.key, b, strong, self.prev))
        return self.sample(probs, tones, returning)

    def sample(self, probs, tones, returning):
        self.prev.fill(0)
        lanes = []
        for i, p in enumerate(probs):
            hits = set()
            noise = self.rng.gumbel(size=48) * (0.105 if not returning else 0.145)
            for k in np.argsort(-(p + noise)):
                k = int(k)
                if i == 5 and k % 3:
                    continue
                if len(hits) >= max(1, round(float(p.sum()))) or p[k] < 0.035:
                    continue
                if all(abs(k - h) >= (2 if i == 2 else 3) for h in hits):
                    hits.add(k)
            lanes.append(hits)
            self.prev[i, list(hits)] = 1
        steps = sorted(k // 3 for k in lanes.pop())
        self.lines.append(
            [(j, int(np.argmax(tones[j] + self.rng.gumbel(size=12) * 0.55))) for j in steps]
        )
        return lanes
