"""Regularized Bradley–Terry models over audible MIDI decisions, by excerpt."""

import numpy as np

SCOPES = ("Full", "Drop", "Chorus", "Verse")
GROUPS = ("melody", "rhythm", "ensemble", "form")


def describe(x):
    f = x.reshape(-1, 10)
    lead = f[:, 0] > 0
    pitch = f[lead, 0]
    kick = f[:, 5] > 0
    bass = f[:, 4] > 0
    energy = np.sqrt(x[:, :, 9].sum(1))
    activity = x[:, :, 8].sum(1)
    # Adjacent pairs correspond to GROUPS. Saturate outliers at musical scales.
    return (
        np.clip(
            [
                lead.mean() * 2,
                np.abs(np.diff(pitch)).mean() / 7 if len(pitch) > 1 else 0,
                kick.mean() * 3,
                f[1::2, 8].sum() / max(1, f[:, 8].sum()) * 2,
                (kick & bass).sum() / max(1, kick.sum()),
                (f[:, 6:8] > 0).sum() / max(1, lead.sum()),
                energy.std() / max(0.01, energy.mean()) * 2,
                np.abs(np.diff(activity)).mean() / max(1, activity.mean()) * 2 if len(x) > 1 else 0,
            ],
            0,
            1,
        )
        .round(5)
        .tolist()
    )


def profiles(x, sections):
    result = {"Full": describe(x)}
    for section in sections:
        key = section["name"]
        if key in SCOPES and key not in result and section["bars"] >= 4:
            start = section["first_bar"] - 1
            result[key] = describe(x[start : start + 4])
    return result


class Preferences:
    def __init__(self, pairs):
        self.models = {}
        grouped = {}
        for pair in pairs:
            scope, reason = pair["scope"], pair["reason"]
            a, b = np.array([pair["a"], pair["b"]], dtype=float)
            choice = pair["choice"]
            if (
                scope not in SCOPES
                or reason not in (*GROUPS, "all")
                or choice not in (-1, 0, 1)
                or a.shape != (8,)
                or not np.all((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1))
            ):
                raise ValueError("Повреждено сравнение A/B.")
            mask = np.repeat([reason in ("all", g) for g in GROUPS], 2)
            grouped.setdefault(scope, []).append(
                ((a - b) * mask, (choice + 1) / 2, (a + b) / 2, mask)
            )
        for scope, rows in grouped.items():
            delta, y, mid, mask = map(np.asarray, zip(*rows))
            center = (mid * mask).sum(0) / np.maximum(1, mask.sum(0))
            x = delta * 4
            w = np.zeros(8)
            for _ in range(16):
                p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
                gradient = x.T @ (p - y) + w
                hessian = x.T @ ((p * (1 - p))[:, None] * x) + np.eye(8)
                step = np.linalg.solve(hessian, gradient)
                w -= step
                if np.linalg.norm(step) < 1e-7:
                    break
            self.models[scope] = w, center, len(rows)

    def score(self, profiles):
        count = sum(n for _, _, n in self.models.values())
        contributions = {}
        for scope, (w, center, n) in self.models.items():
            if scope in profiles:
                contributions[scope] = (
                    ((profiles[scope] - center) * 4 * w * n / count).round(6).tolist()
                )
        raw = sum(sum(v) for v in contributions.values())
        return round(float(4 * np.tanh(raw)), 3), contributions
