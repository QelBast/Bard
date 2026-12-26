"""Four-bar drop phrases with a small conditional rhythm network."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .core import Note

MODES = ("auto", "dialog", "pulse", "flight", "off")
BAR = 1920
DEFAULT = Path(__file__).with_name("drop36.json")


def load(path=DEFAULT):
    if path.stat().st_size > 65536:
        raise ValueError("Слишком большой профиль дропа")
    obj = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(obj, dict) or obj.get("schema") != "bard.drop/1":
        raise ValueError("Нужен профиль .barddrop")
    net = []
    for k, shape in zip("wbvc", [(22, 24), (24,), (24, 16), (16,)], strict=True):
        a = np.asarray(obj.get(k))
        if (
            a.shape != shape
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or abs(a).max() > 24
        ):
            raise ValueError("Повреждена модель дропа")
        net.append(a)
    return net


def features(kicks, bar, count, repeat):
    return (
        [float(i in kicks) for i in range(16)]
        + [float(i == bar % 4) for i in range(4)]
        + [bar / max(1, count - 1), float(repeat)]
    )


def predict(net, x):
    w, b, v, c = net
    return 1 / (1 + np.exp(-np.clip(np.tanh(x @ w + b) @ v + c, -15, 15)))


def plan(song, report, net, mode, amount, seed, pinned, manual=False):
    if mode == "off" or not amount:
        return
    rng = np.random.default_rng(seed + 3600)
    power = amount / 100
    genre = report.get("_synth_genre", "")
    automatic = mode == "auto"
    if automatic and genre in ("trap", "dark-trap", "hard-trap", "trap-metal"):
        return
    if automatic:
        mode = {
            "riddim-dubstep": "pulse",
            "melodic-dubstep": "flight",
            "trance": "flight",
            "brazilian-phonk": "pulse",
            "dnb": "pulse",
        }.get(genre, "dialog")
    parts = song.tracks
    locked = set(pinned)
    if automatic and genre and genre != "trance":
        locked.update((1, 5))
    if manual:
        locked.update((8, 10, 11))
    drops = [s for s in report["sections"] if s["name"] == "Drop"]
    if not drops:
        return
    log = []
    for ordinal, section in enumerate(drops):
        first = section["first_bar"] - 1
        count = section["bars"]
        start = first * BAR
        finish = start + count * BAR
        group = {}
        for i, t in enumerate(parts[1:], 1):
            group[i] = [n for n in t.notes if start <= n.start < finish]
            if i not in locked:
                t.notes = [n for n in t.notes if n.start < start or n.start >= finish]
        prev = None
        for b in range(count):
            base = start + b * BAR
            pos = b % 4
            answer = pos in (1, 3)
            variation = (b // 4 + ordinal) % 2
            turn = pos == 3
            stop = turn and (b == count - 1 or variation or mode == "dialog")
            cut = BAR - (int(360 * power) if stop else 0)
            rows = {i: [n for n in ns if base <= n.start < base + BAR] for i, ns in group.items()}
            kicks = {min(15, round((n.start - base) / 120)) for n in rows[1]}
            pred = predict(net, features(kicks, b, count, ordinal > 0))
            # Keep downbeats, alternate space and dense replies. Rank six proposals.
            anchor = {0}
            if mode == "dialog":
                rhythm = {0, 3, 7, 10, 14} if answer else {0, 6, 8, 11}
                density = 6 if answer else 3
            elif mode == "pulse":
                rhythm = {0, 2, 5, 7, 10, 13, 15} if variation else {0, 3, 6, 9, 12, 14}
                density = 6 + int(turn)
            else:
                rhythm = {0, 4, 8, 12} if not answer else {0, 3, 6, 10, 14}
                density = 4 + int(answer)
            target = density + int(ordinal > 0 and answer)
            original = {min(15, round((n.start - base) / 120)) for n in rows[5]}
            target = max(1, round(target * power + len(original) * (1 - power)))
            options = []
            scores = pred * 0.85 + np.array(
                [
                    0.76 * (j in rhythm) + 0.22 * (j in kicks) + 0.14 * variation * (j % 3 == 1)
                    for j in range(16)
                ]
            )
            scores = scores * power + np.array([2 * (j in original) for j in range(16)]) * (
                1 - power
            )
            for _ in range(6):
                take = set(anchor)
                for step in np.argsort(-(scores + rng.normal(0, 0.32 * power, 16))):
                    if len(take) >= target:
                        break
                    if step * 120 >= cut - 60 or (step == 8 and mode != "flight" and not answer):
                        continue
                    if not answer and any(abs(step - j) < 2 for j in take):
                        continue
                    take.add(int(step))
                value = (
                    sum(scores[j] for j in take)
                    - 0.42 * (take == prev)
                    + rng.uniform(0, 0.23) * power
                )
                options.append((value, sorted(take)))
            steps = max(options, key=lambda x: x[0])[1]
            prev = set(steps)
            if 5 not in locked and (power >= 0.5 or rng.random() < 2 * power):
                root = report["chart"][first + b][0]
                pitch = min(range(31, 49), key=lambda p: (p % 12 != root, abs(p - 39)))
                bass = []
                for j, (a, z) in enumerate(zip(steps, steps[1:] + [16])):
                    duration = round(
                        (z - a) * 120 * (0.55 if mode == "pulse" else 0.78 if answer else 0.94)
                    )
                    p = pitch + 12 * int(answer and j % 3 == 1 and mode != "flight")
                    v = 114 if a == 0 else 106 if a in kicks else 96
                    bass.append(Note(base + a * 120, base + min(cut, a * 120 + duration), p, v, 0))
                rows[5] = bass
            if 1 not in locked:
                hits = {0}
                if mode == "pulse":
                    hits.update((4, 8, 12))
                elif mode == "flight":
                    hits.update((6, 12) if answer else (4, 8, 12))
                else:
                    hits.update((3, 10, 14) if answer else (7, 12))
                if variation and turn:
                    hits.add(11)
                if power >= 0.5:
                    rows[1] = [
                        Note(base + j * 120, base + j * 120 + 76, 36, 119 if not j else 110, 9)
                        for j in sorted(hits)
                        if j * 120 < cut
                    ]
            if turn and power > 0.25:
                for i, pitch, interval in ((2, 38, 120), (3, 42, 80)):
                    if i in locked:
                        continue
                    rows[i] = [n for n in rows[i] if n.start < base + 1080]
                    for tick in range(1080, cut - 50, interval):
                        rows[i].append(
                            Note(
                                base + tick,
                                base + tick + 55,
                                pitch,
                                min(122, 67 + (tick - 1080) // 15),
                                9,
                            )
                        )
            for i, ns in rows.items():
                if i in locked:
                    continue
                for n in ns:
                    if n.start >= base + cut:
                        continue
                    gain = 1.0
                    if i >= 6:
                        if mode == "dialog":
                            gain = 0.85 if answer else 0.32
                        if mode == "pulse":
                            gain = 0.42 if i != 7 else 0.95
                        if mode == "flight":
                            gain = 1.12 if i in (8, 9) else 0.83
                    # Preserve note ends across bar lines except at a deliberate stop.
                    end = min(n.end, base + cut) if stop else n.end
                    parts[i].notes.append(
                        replace(
                            n,
                            end=end,
                            velocity=int(
                                np.clip(round(n.velocity * (1 + (gain - 1) * power)), 1, 127)
                            ),
                        )
                    )
            log.append(
                dict(
                    tick=base,
                    answer=answer,
                    turn=turn,
                    variation=variation,
                    cut=cut,
                    returning=ordinal > 0,
                )
            )
        for i, t in enumerate(parts[1:], 1):
            if i not in locked:
                t.notes.sort()
        section["notes"] = {
            t.name: sum(start <= n.start < finish for n in t.notes) for t in parts[1:]
        }
    report["drop36"] = dict(mode=mode, strength=amount, phrases=log, candidates=6)


def automate(data, report):
    cfg = report.get("drop36")
    if not cfg:
        return
    pinned = data.get("pinned", [])
    tracks = data["tracks"]
    amount = cfg["strength"] / 100
    mode = cfg["mode"]
    if 5 not in pinned and data.get("studio_mix", {}).get("5", {}).get("instrument") == "neural":
        curves = tracks[5].get("curves", {})
        for k, j in zip(("fm", "morph", "cutoff", "motion", "drive"), range(5)):
            if not curves.get(k):
                continue
            table = {p["tick"]: p["value"] for p in curves[k]}
            for bar in cfg["phrases"]:
                tick = bar["tick"]
                if tick not in table:
                    continue
                old = table[tick]
                for h in (0, 1):
                    reply = bool(bar["answer"]) ^ (h == 1 and bar["variation"] == 1)
                    a, b = {
                        "dialog": ((0.84, 0.12, 0.32, 0.48, 0.55), (0.10, 0.83, 0.93, 0.97, 0.25)),
                        "pulse": ((0.44, 0.73, 0.67, 0.95, 0.54), (0.9, 0.19, 0.3, 0.8, 0.76)),
                        "flight": ((0.06, 0.21, 0.82, 0.49, 0.17), (0.26, 0.66, 0.65, 0.78, 0.23)),
                    }[mode]
                    value = (b if reply else a)[j]
                    if bar["returning"]:
                        value = 0.75 * value + 0.25 * (a if reply else b)[j]
                    table[tick + h * 960] = round(old + (value - old) * amount * 0.87, 5)
            curves[k] = [dict(tick=t, value=v) for t, v in sorted(table.items())]
    if 4 not in pinned:
        sweep = {}
        for s in report["sections"]:
            if s["name"] != "Drop":
                continue
            tick = (s["first_bar"] - 1) * BAR
            if tick >= BAR:
                sweep.update({tick - BAR: 0, tick - 40: amount, tick: 0})
        if sweep:
            tracks[4].setdefault("curves", {})["rise"] = [
                dict(tick=k, value=v) for k, v in sorted(sweep.items())
            ]
