"""Translate listener evidence into bounded priors before sampling any notes."""

import json

import numpy as np

from .neural_critic import Listener
from .preferences import SCOPES


def history(args):
    def read(name):
        path = getattr(args, name, None)
        return json.loads(path.read_text(encoding="utf8")) if path else {}

    ratings = read("ratings")
    ratings = list(ratings.values() if isinstance(ratings, dict) else ratings)[-1024:]
    pairs = list(read("pairs").values())[-1024:]
    return (
        Listener(ratings, pairs),
        len(ratings),
        len(pairs),
    )


class PersonalComposer:
    # First eight controls share the ordering of preferences.describe.
    # Two additional controls reflect bass density and motif recall from stars.
    def __init__(self, listener, strength, intent=None):
        levels = np.asarray(strength, dtype=float)
        if levels.shape != (4,) or not np.all((levels >= 0) & (levels <= 100)):
            raise ValueError("Personal Composer expects four percentages")
        self.levels = levels.astype(int).tolist()
        scale = np.r_[np.repeat(levels, 2), levels[2], levels[0]] / 100
        base = np.zeros(10)
        if listener.weights is not None:
            base[[0, 2, 8, 9, 6]] = 5 * listener.weights[19:24]
        models = listener.preferences.models
        if "Full" in models:
            base[:8] += 2 * models["Full"][0]
        intent = intent or {}
        for key, vec in intent.items():
            if key not in SCOPES or np.shape(vec) != (10,) or not np.all(np.abs(vec) <= 1):
                raise ValueError("Invalid composer direction")
        self.controls = {}
        for scope in SCOPES:
            values = base.copy()
            if scope != "Full" and scope in models:
                values[:8] += 3 * models[scope][0]
            prior = np.tanh(values) * scale
            for key in dict.fromkeys(("Full", scope)):
                if key in intent:
                    command = np.asarray(intent[key])
                    prior = np.where(
                        command != 0, command + (1 - abs(command)) * prior * 0.35, prior
                    )
            self.controls[scope] = tuple(float(v) for v in prior.round(5))
        self.active = any(any(v) for v in self.controls.values())
        self.planning = any(self.controls["Full"][6:8])

    def section(self, name):
        return self.controls.get(name, self.controls["Full"])

    def plan_bonus(self, envelope):
        # Section contrast and number of energy transitions per bar.
        contrast, movement = self.controls["Full"][6:8]
        return float(
            3 * contrast * np.std(envelope) + 5 * movement * np.mean(np.abs(np.diff(envelope)))
        )

    def report(self):
        return dict(version=1, active=self.active, levels=self.levels, controls=self.controls)


def groove_bias(values, section, step):
    density, _, kick, offbeat, _, _, contrast, movement, bass, _ = values
    energy = {"Drop": 1, "Chorus": 0.55, "Build": 0.35, "Verse": -0.25}.get(section, -0.85)
    shape = 0.6 * energy * contrast + 0.55 * movement * (-1 if step // 16 % 2 == 0 else 1)
    sync = offbeat * (1.35 if step % 2 else -0.45)
    return [
        1.55 * kick + 0.3 * sync,
        0,
        shape + sync,
        shape + sync,
        1.2 * bass,
        shape + sync,
        shape + 0.6 * sync,
        1.3 * density,
    ]


def voice_bias(values, voice, interval):
    if voice:
        return 1.65 * values[5]
    return 1.65 * values[0] + 0.29 * values[1] * (min(8, abs(interval)) - 3)
