"""Four-bar causal composer with genre-specific residual adapters. NumPy inference."""

import json
from pathlib import Path

import numpy as np

from . import trap42
from .trap42 import KEYS

DEFAULT = Path(__file__).with_name("genre46.bardtrap")
SCHEMA = "bard.genre/2"
MELODY = "bard.melody/1"
CURRENT = DEFAULT.with_name("melody47.bardtrap")
SHAPES = [(40, 112), (40,), (96, 168), (96,), (4, 12, 96), (4, 96, 12), (480, 96), (480,)]


def summary(hits, tones):
    grid = np.asarray(hits).reshape(6, 16, 3).max(axis=2)
    return np.r_[
        grid.ravel(), np.where(np.asarray(tones) < 0, 0, (np.asarray(tones) + 1) / 12)
    ].astype("f")


def context(history, b, strong, previous, ending, next_strong, depth=4):
    size = 112 * depth
    x = np.zeros(size + 8, dtype="f")
    for i, row in enumerate(reversed(history[-depth:])):
        x[112 * i : 112 * (i + 1)] = row
    x[size + b % 4] = 1
    x[-4:] = [strong, previous, ending, next_strong]
    return x


class Model:
    depth = 4

    def __init__(self, obj):
        if obj["schema"] == MELODY:
            self.depth = 16
        if obj["schema"] not in (SCHEMA, MELODY) or obj.get("genres") != list(KEYS):
            raise ValueError("Неверная модель Genre Composer")
        self.params = [np.asarray(t, dtype="f") for t in obj["params"]]
        expected = (
            SHAPES if self.depth == 4 else [*SHAPES[:2], (96, 648), *SHAPES[3:6], (483, 96), (483,)]
        )
        if [t.shape for t in self.params] != expected or any(
            not np.isfinite(t).all() or abs(t).max() > 100 for t in self.params
        ):
            raise ValueError("Проверьте веса Genre Composer")
        self.kit = trap42.load().kit

    def predict(self, x, genre):
        w, b, h, c, u, v, o, d = self.params
        state = np.maximum(0, x[:-8].reshape(self.depth, 112) @ w.T + b)
        shared = np.tanh(np.einsum("ij,j->i", h, np.r_[state.ravel(), x[-8:]]) + c)
        adapted = shared + v[genre] @ np.tanh(u[genre] @ shared)
        logits = np.einsum("ij,j->i", o, adapted) + d
        result = (
            1 / (1 + np.exp(-np.clip(logits[:288], -40, 40))).reshape(6, 48),
            logits[288:480].reshape(16, 12),
        )
        if self.depth == 16:
            return (*result, 1 / (1 + np.exp(-np.clip(logits[480:], -40, 40))))
        return result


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
        self.colors = []
        self.themes = {}
        self.recalls = 0

    def compose(self, name, b, count, returning, next_name):
        active = name in ("Drop", "Chorus")
        ending = b + 1 == count
        after = next_name in ("Drop", "Chorus") if ending else active
        if ending and active != after:
            self.transitions += 1
        x = context(
            self.history, b, active, self.previous, b % 4 == 3 or ending, after, self.layers.depth
        )
        probs, tones, *color = self.layers.predict(x, KEYS.index(self.key))
        if color:
            self.colors.append(color[0].tolist())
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
        if color and name in ("Verse", "Chorus", "Drop"):
            # Recall two bars of the opening phrase over the current bass root.
            if b % 8 < 2 and b % 2 in self.themes:
                anchor = self.themes[b % 2]
                tail = [pair for pair in line if pair[0] >= 10]
                line = [pair for pair in anchor if pair[0] < 10] + tail
                self.recalls += 1
            elif b < 2 and line:
                self.themes.setdefault(b, tuple(line))
            if b % 4 == 3 and line:
                line = [(j, p) for j, p in line if j < 13]
                if line:
                    j, _ = line[-1]
                    line[-1] = (j, 0 if ending else 7)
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
        self.history = self.history[-self.layers.depth :]
