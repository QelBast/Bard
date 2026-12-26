"""CPU style encoder. Ordered phrase and energy summaries never store note sequences."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name("style_encoder_v1.json")


def timeline(song, pack=False):
    from .personal import drum, lane

    bars = max(1, (max(t.length() for t in song.tracks) + 4 * song.ppq - 1) // (4 * song.ppq))
    # Pitch, bass onset, kick onset, other voice onset, energy proxy.
    rows = np.zeros((bars * 16, 5), dtype=float)
    roles = {"blue channel": 0, "orange channel": 1, "gray channel": 2, "yellow channel": 3}
    for t in song.tracks:
        if not t.notes:
            continue
        if pack:
            if t.name not in roles:
                continue
            role = roles[t.name]
        elif t.role == "drums":
            role = 2
        elif (
            t.role in ("inner", "counter")
            or "counter" in t.name.lower()
            or "inner voice" in t.name.lower()
        ):
            role = 3
        else:
            role = {4: 1, 7: 0}.get(lane(t), 3)
        for n in t.notes:
            i = min(len(rows) - 1, round(n.start * 4 / song.ppq))
            if role == 0:
                rows[i, 0] = max(rows[i, 0], n.pitch + 1)
            elif role != 2 or pack or drum(n.pitch, t.name) == 0:
                rows[i, role] = 1
            rows[i, 4] += (n.velocity / 100) ** 2 * (
                1 + min(2, (n.end - n.start) / song.ppq) * 0.25
            )
    return rows


def describe(rows):
    bars = len(rows) // 16
    x = np.zeros(20)
    mask = np.zeros(20, dtype=bool)
    lead, bass, kick, other = (rows[:, i] > 0 for i in range(4))
    # Local phrase density and register contour, relative to each four-bar group.
    if bars >= 4 and lead.sum() >= 4:
        frames = rows[: bars // 4 * 64, 0].reshape(-1, 4, 16)
        frames = frames[(frames > 0).sum(axis=(1, 2)) >= 4]
        if len(frames):
            counts = (frames > 0).sum(axis=2)
            x[:4] = (
                (counts - counts.mean(1, keepdims=True)) / (counts.mean(1, keepdims=True) + 1)
            ).mean(0)
            avg = frames.sum((1, 2)) / counts.sum(1)
            x[4:8] = (((frames.sum(2) / counts.clip(1) - avg[:, None]) * (counts > 0)) / 6).mean(0)
            mask[:8] = True
    for pos, lag in [(8, 32), (9, 64)]:
        if len(rows) <= lag:
            continue
        a, b = lead[:-lag], lead[lag:]
        if (a | b).sum() >= 4:
            both = a & b
            same = np.abs(rows[:-lag, 0] - rows[lag:, 0]) <= 2
            x[pos] = 2 * ((both.sum() + (both & same).sum()) / (2 * (a | b).sum())) - 1
            mask[pos] = True
    # Contrast co-attacks against independent placement at the same density.
    for pos, a, b in [(10, bass, kick), (11, other, lead)]:
        if a.sum() >= 3 and b.sum() >= 3:
            x[pos] = np.clip(2 * ((a & b).sum() / a.sum() - b.mean()), -1, 1)
            mask[pos] = True
    if bars >= 8:
        power = np.sqrt(rows[:, 4].reshape(-1, 16).sum(1))
        curve = np.array([v.mean() for v in np.array_split(power, 8)])
        x[12:] = (curve - curve.mean()) / (curve.mean() + 0.01) * 1.8
        mask[12:] = True
    return x.clip(-1, 1), mask


@lru_cache(maxsize=1)
def weights():
    return [(np.asarray(w), np.asarray(b)) for w, b in json.loads(MODEL.read_text(encoding="utf8"))]


def layers(x, pairs):
    for w, b in pairs:
        x = np.tanh(w @ x + b)
    return x


def encode(samples):
    values, masks = map(np.asarray, zip(*samples))
    x = (values * masks).sum(0) / masks.sum(0).clip(1)
    mask = masks.any(0)
    if not mask.any():
        return None
    z = layers(x, weights()[:2])
    encoded = dict(version=1, code=z.round(7).tolist(), mask=mask.tolist())
    encoded["energy"] = decode(encoded)[12:].round(4).tolist()
    return encoded


def decode(data):
    z = np.asarray(data["code"])
    mask = np.asarray(data["mask"])
    if (
        data["version"] != 1
        or z.shape != (12,)
        or mask.shape != (20,)
        or not np.isfinite(z).all()
        or np.max(abs(z)) > 1
    ):
        raise ValueError("Повторите анализ MIDI для Style Encoder.")
    return layers(z, weights()[2:]) * mask.astype(bool)


class Expression:
    def __init__(self, data, phrases, interaction, climax):
        if not all(0 <= x <= 1 for x in (phrases, interaction, climax)):
            raise ValueError("Проверьте силу стиля.")
        self.features = decode(data) * np.repeat([phrases, interaction, climax], [10, 2, 8])
        self.recall = 16 + round(7 * self.features[8] + 5 * self.features[9])

    def voice(self, v, bar, pitch, lead_on, anchor=False):
        x = self.features
        if v == 0:
            # On downbeats give register a stronger prior. Keep passing
            # motion and offbeat activity primarily under Composer control.
            contour = x[4 + bar]
            target = 77 + 6 * contour
            focus = abs(contour) * (0.95 if anchor else 0.24)
            return 1.9 * x[bar] + focus * (3 - abs(pitch - target))
        return 2.1 * x[11] * (1 if lead_on else -1)

    def energy(self, bar, bars):
        return float(np.interp((bar + 0.5) * 8 / bars - 0.5, range(8), self.features[12:]))

    def arrange(self, hits, bar, bars, rng):
        energy = self.energy(bar, bars)
        out = []
        for row in hits:
            r = row.copy()
            link = self.features[10] * (1 if r[0] else -0.55)
            for lane in (2, 3, 4, 5, 6):
                change = 0.55 * energy + (0.85 * link if lane == 4 else 0)
                if (
                    change > 0
                    and not r[lane]
                    and rng.random() < change * (0.8 if lane == 4 and r[0] else 0.32)
                ):
                    r[lane] = True
                elif change < 0 and r[lane] and rng.random() < -change:
                    r[lane] = False
            out.append(r)
        return out
