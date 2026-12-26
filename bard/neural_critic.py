"""CPU inference for three symbolic critics and a listener-specific regression head."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .preferences import Preferences, profiles

MODEL = Path(__file__).with_name("neural_critic_v1.json")
AXES = ("expression", "development", "interaction")
WIDTH = 24


def frames(song, bars):
    # Sixteenths. Separate pitch, dynamics, articulation and ensemble activity.
    x = np.zeros((bars * 16, 10))
    for t in song.tracks:
        for n in t.notes:
            i = min(len(x) - 1, round(n.start / 120))
            if t.role == "lead":
                x[i, :4] = (n.pitch + 1, n.velocity, n.end - n.start, n.start - i * 120)
            elif t.role == "bass":
                x[i, 4] = n.pitch + 1
            elif t.name == "Kick":
                x[i, 5] = 1
            elif t.role == "counter":
                x[i, 6] = n.pitch + 1
            elif t.role == "inner":
                x[i, 7] = n.pitch + 1
            x[i, 8] += 1
            x[i, 9] += (n.velocity / 100) ** 2
    return x.reshape(bars, 16, 10)


def mean(x):
    return float(np.mean(x)) if len(x) else 0.0


def features(x, axis):
    f = x.reshape(-1, 10)
    lead = f[:, 0] > 0
    if axis == 0:
        p, v, g, t = f[lead, :4].T
        d = np.diff(p)
        strong = np.flatnonzero(lead) % 4 == 0
        return [
            np.std(v) if len(v) else 0,
            mean(abs(np.diff(v))),
            mean(v[strong]) - mean(v[~strong]),
            mean(abs(np.diff(g))),
            mean(abs(t)),
            mean(abs(d) > 7),
            mean(d == 0),
            mean(d[:-1] * d[1:] < 0),
            mean(abs(d)),
        ]
    if axis == 1:
        activity = x[:, :, 8].sum(1)
        energy = np.sqrt(x[:, :, 9].sum(1))

        def distance(y, lag):
            return mean(abs(y[:-lag] - y[lag:])) / (mean(abs(y)) + 0.01)

        def echo(lag):
            a, b = lead[:-lag], lead[lag:]
            return ((a & b) & (abs(f[:-lag, 0] - f[lag:, 0]) <= 2)).sum() / max(1, (a | b).sum())

        return [
            distance(activity, 1),
            distance(activity, 4),
            distance(energy, 1),
            distance(energy, 4),
            np.std(energy) / (mean(energy) + 0.01),
            echo(16),
            echo(32),
            echo(64),
            mean(np.diff(energy)[:-1] * np.diff(energy)[1:] < 0),
        ]
    bass, kick, counter, inner = [f[:, k] > 0 for k in (4, 5, 6, 7)]

    def together(a, b):
        return (a & b).sum() / max(1, a.sum())

    def discord(i, j):
        a, b = f[:, i], f[:, j]
        diff = abs(a - b)[(a > 0) & (b > 0)] % 12
        return mean((diff == 1) | (diff == 11) | (diff == 6))

    return [
        together(bass, kick),
        together(kick, bass),
        together(counter, lead),
        together(inner, lead),
        together(bass, lead),
        discord(0, 6),
        discord(0, 4),
        discord(4, 7),
        discord(0, 7),
    ]


@lru_cache(maxsize=1)
def load():
    return json.loads(MODEL.read_text(encoding="utf8"))


def predict(x):
    result = {}
    embedding = []
    for j, axis in enumerate(AXES):
        head = load()[axis]
        raw = np.asarray(features(x, j))
        z = np.clip((raw - head["center"]) / head["scale"], -4, 4)
        h = np.tanh(np.asarray(head["w"]) @ z + head["b"])
        y = float(h @ head["out"] + head["bias"])
        result[axis] = round(float(1 / (1 + np.exp(-np.clip(y, -12, 12)))), 5)
        embedding.extend((h[:6] - head["listener_center"]) / head["listener_scale"])
    return result, embedding


class Listener:
    """Regularized linear readout fitted afresh from explicitly rated finalists."""

    def __init__(self, ratings, pairs=()):
        self.preferences = Preferences(pairs)
        self.weights = None
        if not ratings:
            return
        x = np.array([r["vector"] for r in ratings], dtype=float)
        y = np.array([r["stars"] for r in ratings], dtype=float)
        if (
            x.shape != (len(y), WIDTH)
            or y.shape != (len(ratings),)
            or not np.isfinite(x).all()
            or np.max(abs(x)) > 1.001
            or not np.isin(y, [1, 2, 3, 4, 5]).all()
        ):
            raise ValueError("Повреждены оценки Neural Critic.")
        self.weights = np.linalg.solve(x.T @ x + 5 * np.eye(WIDTH), x.T @ ((y - 3) / 2))

    def adjustment(self, vector):
        return 0.0 if self.weights is None else round(float(6 * np.tanh(self.weights @ vector)), 3)


def assess(take, bars, components, listener, sections=()):
    x = frames(take, bars)
    predictions, embedding = predict(x)
    # Listener features add tempo, note density and rhythmic preferences.
    tempo = next((e["tempo"] for e in take.tracks[0].events if e["type"] == "set_tempo"), 500000)
    f = x.reshape(-1, 10)
    vector = embedding + [
        (60000000 / tempo - 125) / 100,
        (mean(f[:, 0] > 0) - 0.25) * 4,
        (mean(f[:, 5]) - 0.16) * 8,
        (mean(f[:, 4] > 0) - 0.2) * 5,
        3 * (components["motifs"] - 0.7),
        3 * (components["contrast"] - 0.8),
    ]
    vector = np.clip(vector, -1, 1).round(5).tolist()
    decisions = profiles(x, sections)
    bonus, effects = listener.preferences.score(decisions) if listener else (0.0, {})
    stars = listener.adjustment(vector) if listener else 0.0
    return dict(
        **predictions,
        vector=vector,
        decisions=decisions,
        pair_adjustment=bonus,
        effects=effects,
        adjustment=round(max(-6.0, min(6.0, stars + bonus)), 3),
    )
