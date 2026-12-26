"""Four-bar causal composer with genre-specific residual adapters. NumPy inference."""

import json
from pathlib import Path

import numpy as np

from . import trap42
from .trap42 import KEYS

DEFAULT = Path(__file__).with_name("genre46.bardtrap")
SCHEMA = "bard.genre/2"
SHAPES = [(40, 112), (40,), (96, 168), (96,), (4, 12, 96), (4, 96, 12), (480, 96), (480,)]


def summary(hits, tones):
    grid = np.asarray(hits).reshape(6, 16, 3).max(axis=2)
    return np.r_[
        grid.ravel(), np.where(np.asarray(tones) < 0, 0, (np.asarray(tones) + 1) / 12)
    ].astype("f")


def context(history, b, strong, previous, ending, next_strong):
    x = np.zeros(456, dtype="f")
    for i, row in enumerate(reversed(history[-4:])):
        x[112 * i : 112 * (i + 1)] = row
    x[448 + b % 4] = 1
    x[-4:] = [strong, previous, ending, next_strong]
    return x


class Model:
    def __init__(self, obj):
        if obj["schema"] != SCHEMA or obj.get("genres") != list(KEYS):
            raise ValueError("Неверная модель Genre Composer")
        self.params = [np.asarray(t, dtype="f") for t in obj["params"]]
        if [t.shape for t in self.params] != SHAPES or any(
            not np.isfinite(t).all() or abs(t).max() > 100 for t in self.params
        ):
            raise ValueError("Проверьте веса Genre Composer")
        self.kit = trap42.load().kit

    def predict(self, x, genre):
        w, b, h, c, u, v, o, d = self.params
        state = np.maximum(0, x[:448].reshape(4, 112) @ w.T + b)
        shared = np.tanh(np.einsum("ij,j->i", h, np.r_[state.ravel(), x[448:]]) + c)
        adapted = shared + v[genre] @ np.tanh(u[genre] @ shared)
        logits = np.einsum("ij,j->i", o, adapted) + d
        return 1 / (1 + np.exp(-np.clip(logits[:288], -40, 40))).reshape(6, 48), logits[
            288:
        ].reshape(16, 12)


def load(path=DEFAULT):
    if path.stat().st_size > 3000000:
        raise ValueError("Слишком большая модель Trap")
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict):
        raise ValueError("Неверный файл Genre Composer")
    if obj.get("schema") == trap42.SCHEMA:
        return trap42.load(path)
    try:
        return Model(obj)
    except (KeyError, TypeError, OverflowError) as e:
        raise ValueError("Повреждена модель Genre Composer") from e


class Player(trap42.Player):
    def __init__(self, layers, key, seed, bpm=140):
        super().__init__(layers, key, seed, bpm)
        self.history = []
        self.previous = False
        self.transitions = 0
        self.replaced = 0
        self.patterns = []

    def compose(self, name, b, count, returning, next_name):
        active = name in ("Drop", "Chorus")
        ending = b + 1 == count
        after = next_name in ("Drop", "Chorus") if ending else active
        if ending and active != after:
            self.transitions += 1
        x = context(self.history, b, active, self.previous, b % 4 == 3 or ending, after)
        probs, tones = self.layers.predict(x, KEYS.index(self.key))
        self.previous = active
        choices = []
        for attempt in range(4):
            lanes = self.sample(probs, tones, returning)
            line = self.lines.pop()
            # Score candidates jointly. Keep the downbeat and leave space before drops.
            if name in ("Drop", "Chorus", "Verse"):
                lanes[0].add(0)
                lanes[4].add(0)
                if ending and after != active:
                    for i in (0, 2, 4):
                        lanes[i].difference_update(range(42, 48))
                    line = [pair for pair in line if pair[0] < 14]
            pattern = tuple(tuple(sorted(lane)) for lane in lanes) + (tuple(line),)
            repeats = self.patterns[-8:].count(pattern)
            echo = sum(tuple(line) == p[-1] for p in self.patterns[-4:])
            score = 3 * repeats + 0.55 * echo + 0.15 * len(lanes[4] - lanes[0]) + 0.05 * attempt
            choices.append((score, pattern, lanes, line))
        score, pattern, lanes, line = min(choices, key=lambda item: item[0])
        if pattern != choices[0][1]:
            self.replaced += 1
        self.patterns.append(pattern)
        self.lines.append(line)
        self.remember(lanes, line)
        return lanes

    def remember(self, lanes, line, update=False):
        hits = np.zeros((6, 48))
        tones = np.full(16, -100)
        for i, steps in enumerate(lanes):
            hits[i, list(steps)] = 1
        for j, p in line:
            hits[5, j * 3] = 1
            tones[j] = p
        if update:
            self.history.pop()
        self.history.append(summary(hits, tones))
        self.history = self.history[-4:]
