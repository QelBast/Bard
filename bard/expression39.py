"""Phrase-conditioned lead articulation. CC11 and bend curves use normalized values."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).with_suffix(".json")


def load(path=DEFAULT):
    if path.stat().st_size > 65536:
        raise ValueError("Слишком большой профиль артикуляции")
    obj = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(obj, dict) or obj.get("schema") != "bard.expression/1":
        raise ValueError("Нужен профиль .bardexpr")
    net = []
    for k, shape in zip("wbvc", [(8, 16), (16,), (16, 3), (3,)], strict=True):
        a = np.asarray(obj.get(k))
        if (
            a.shape != shape
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or np.max(abs(a)) > 32
        ):
            raise ValueError("Повреждена модель артикуляции")
        net.append(a)
    return net


def features(notes, i, ppq):
    n = notes[i]
    prev = notes[i - 1] if i else None
    nxt = notes[i + 1] if i + 1 < len(notes) else None
    gap = (n.start - prev.end) / ppq if prev else 2
    after = (nxt.start - n.end) / ppq if nxt else 2
    step = (n.pitch - prev.pitch) if prev else 0
    beat = round(n.start * 4 / ppq) % 16
    return [
        min(1, (n.end - n.start) / ppq),
        float(beat == 0),
        float(beat % 4 == 0),
        min(1, max(0, gap)),
        min(1, max(0, after)),
        min(1, abs(step) / 7),
        float(step > 0),
        float(step == 0),
    ]


def apply(project, report, net, amount, glide, bend, pins, manual):
    if not amount or manual:
        return {}
    w, b, v, c = net
    power = amount / 100
    result = {}
    for index, track in enumerate(project.tracks):
        if index in pins or track.role != "lead" or not track.notes:
            continue
        notes = sorted(track.notes)
        channel = notes[0].channel
        if any(n.channel != channel for n in notes) or any(
            a.end > b.start for a, b in zip(notes, notes[1:])
        ):
            continue
        if any(
            n.channel == channel
            for other in project.tracks
            if other is not track
            for n in other.notes
        ):
            continue
        if any(e["type"] == "pitchwheel" or e.get("control") == 11 for e in track.events):
            continue
        wheel = {0: 0.5}
        volume = {0: 1.0}
        updated = []
        ppq = project.ppq
        inputs = np.array([features(notes, i, ppq) for i in range(len(notes))])
        y = 1 / (1 + np.exp(-np.clip(np.tanh(inputs @ w + b) @ v + c, -20, 20)))
        slides = 0
        for i, n in enumerate(notes):
            accent, slide, fall = y[i]
            length = n.end - n.start
            start = n.start
            prev = notes[i - 1] if i else None
            gap = start - prev.end if prev else ppq
            step = prev.pitch - n.pitch if prev else 0
            vel = round(n.velocity * (1 - power * 0.75) + 127 * accent * power * 0.75)
            updated.append(replace(n, velocity=max(1, min(127, vel))))
            if length < 12:
                continue
            wheel[max(0, start - 1)] = 0.5
            volume[max(0, start - 1)] = 1.0
            volume[start] = round(1 - power * (0.035 + 0.14 * (1 - accent)), 5)
            volume[start + length // 3] = 1.0
            volume[start + length * 3 // 4] = round(1 - power * fall * 0.26, 5)
            volume[n.end - 2] = round(1 - power * fall * 0.78, 5)
            volume[n.end] = 1.0
            slide_ticks = min(length // 2, round(ppq * 0.24 * glide / 100))
            if glide and step and gap <= ppq * 0.14 and slide_ticks >= 6 and slide > 0.22:
                slides += 1
                initial = max(-2, min(2, step)) * min(1, slide * 1.45)
                for dt in range(0, slide_ticks, 6):
                    wheel[start + dt] = 0.5 + power * initial / 4 * (1 - dt / slide_ticks) ** 2
                wheel[start + slide_ticks] = 0.5
            elif bend and gap > ppq * 0.17:
                wheel[start] = 0.5 - 0.16 * power * bend / 100
                wheel[start + min(length // 3, 48)] = 0.5
            if bend and length >= ppq * 0.4 and inputs[i, 4] > 0.12:
                tail = min(length // 3, 112)
                for dt in range(0, tail, 6):
                    wheel[n.end - tail + dt] = (
                        0.5 - 0.38 * power * (bend / 100) * fall * (dt / tail) ** 2
                    )
            wheel[n.end] = 0.5
        track.notes = updated
        for points, spacing in ((wheel, 6), (volume, 18)):
            keys = sorted(points)
            for a, bound in zip(keys, keys[1:]):
                if points[a] != points[bound]:
                    for tick in range(a + spacing, bound, spacing):
                        points[tick] = points[a] + (points[bound] - points[a]) * (tick - a) / (
                            bound - a
                        )

        def knots(points):
            return [dict(tick=t, value=round(float(val), 6)) for t, val in sorted(points.items())]

        curves = {"expression39": knots(volume)}
        if glide or bend:
            curves["bend39"] = knots(wheel)
        result[index] = curves
        report["expression39"] = dict(
            notes=len(notes), slides=slides, strength=amount, glide=glide, bend=bend
        )
    return result


def midi_events(curves, ch):
    for k in ("bend39", "expression39"):
        for p in curves.get(k, []):
            if k == "bend39":
                yield dict(
                    type="pitchwheel",
                    time=p["tick"],
                    channel=ch,
                    pitch=min(8191, round(p["value"] * 16384) - 8192),
                )
            else:
                yield dict(
                    type="control_change",
                    time=p["tick"],
                    channel=ch,
                    control=11,
                    value=round(127 * p["value"]),
                )


def phase_curve(curve):
    ticks, values = curve
    rates = 2 ** ((values - 0.5) / 3)
    return ticks, np.r_[0, np.cumsum(np.diff(ticks) * (rates[1:] + rates[:-1]) * 0.5)], rates


def phase_at(curve, ticks):
    x, area, rates = curve
    i = np.maximum(0, np.searchsorted(x, ticks, side="right") - 1)
    return area[i] + (ticks - x[i]) * (rates[i] + np.interp(ticks, x, rates)) * 0.5
