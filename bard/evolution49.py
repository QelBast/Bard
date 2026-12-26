"""Phrase contrast scoring and long-form development for the Trap ensemble."""

import copy
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from .trap42 import KEYS

DEFAULT = Path(__file__).with_suffix(".json")
SCHEMA = "bard.evolution/1"
BAR = 1920
WIDTH = 28


def features(grid, genre):
    # Four bars of kick, snare, hat, bass and melodic onsets at 48 steps per bar.
    active = np.asarray(grid, dtype=bool)

    def similarity(a, b):
        return (a & b).sum(axis=-1) / np.maximum(1, (a | b).sum(axis=-1))

    count = active.sum(axis=2)
    return np.concatenate(
        (
            np.eye(4)[KEYS.index(genre)],
            count.mean(0) / 16,
            count.std(0) / 8,
            similarity(active[1:], active[:-1]).mean(0),
            similarity(active[2:], active[:-2]).mean(0),
            [
                similarity(active[:, 0], active[:, 3]).mean(),
                active[:, 0, 0].mean(),
                active[:, 3, 0].mean(),
                active[:, 4, 36:].mean(),
            ],
        )
    ).astype("f")


def load(path=DEFAULT):
    if path.stat().st_size > 100000:
        raise ValueError("Слишком большой профиль аранжировки")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Неверный профиль аранжировки")
    params = [np.asarray(t, dtype="f") for t in data.get("weights", [])]
    if [t.shape for t in params] != [(32, WIDTH), (32,), (1, 32), (1,)] or any(
        not np.isfinite(t).all() or abs(t).max() > 100 for t in params
    ):
        raise ValueError("Проверьте веса профиля")
    return params


def predict(params, grid, genre):
    w, b, v, c = params
    x = features(grid, genre)
    return float((v @ np.tanh(w @ x + b) + c)[0])


def grid(song, bars):
    x = np.zeros((bars, 5, 48), bool)
    for j, i in enumerate((1, 2, 3, 5, 8)):
        for n in song.tracks[i].notes:
            if n.start < bars * BAR:
                x[n.start // BAR, j, n.start % BAR // 40] = True
    for n in song.tracks[10].notes:
        if n.start < bars * BAR:
            x[n.start // BAR, 4, n.start % BAR // 40] = True
    return x


def repetitive(x):
    result = set()
    for i in range(2, len(x)):
        a, b = x[i, [0, 3, 4]], x[i - 2, [0, 3, 4]]
        if a.any() and (a & b).sum() >= 0.85 * (a | b).sum():
            result.add(i)
    return result


def develop(song, report, style, weak):
    chart = report["chart"]
    locked = set(report.get("pinned", []))
    if (report.get("hook_composer") or {}).get("manual"):
        locked.update((8, 10, 11))
    parts = [[[] for _ in chart] for _ in song.tracks]
    for i, t in enumerate(song.tracks):
        for n in t.notes:
            parts[i][n.start // BAR].append(n)
    single = sum(s["name"] == "Drop" for s in report["sections"]) == 1
    source = None
    recalls = []
    answers = []
    gaps = []
    for s in report["sections"]:
        first = s["first_bar"] - 1
        if s["name"] not in ("Drop", "Verse"):
            continue
        drop = s["name"] == "Drop"
        repeat = drop and source is not None
        if drop and not repeat:
            source = first
        if repeat:
            # Leave room for the backbeat before the low end returns.
            gaps.append((first * BAR, first * BAR + (480 if style == "dialog" else 960)))
        for j in range(s["bars"]):
            b = first + j
            base = b * BAR
            if j % 4 == 3 and (b in weak or j == s["bars"] - 1):
                gaps.append((base + BAR - (240 if style == "dialog" else 480), base + BAR))
            if source is None or (first == source and (not single or j < 4)):
                continue
            lead = parts[8][b]
            if 8 not in locked and (
                (drop and j >= 8 and j % 8 < 4)
                or (repeat and j % 8 < 4)
                or (not drop and j % 8 == 2)
                or b in weak
            ):
                origin = source + j % 4
                shift = (chart[b][0] - chart[origin][0] + 6) % 12 - 6
                phrase = []
                for n in parts[8][origin]:
                    tick = base + n.start % BAR
                    pitch = n.pitch + shift
                    if j % 4 == 3 or tick == base:
                        pitch = min(
                            range(55, 89), key=lambda p: (p % 12 not in chart[b], abs(p - pitch))
                        )
                    if style == "break" and j % 2 and tick < base + BAR - 240:
                        tick += 120
                    if phrase and tick <= phrase[-1].start:
                        continue
                    phrase.append(
                        replace(
                            n, start=tick, end=min(base + BAR, tick + n.end - n.start), pitch=pitch
                        )
                    )
                if phrase:
                    lead[:] = phrase
                    recalls.append([origin + 1, b + 1])
            if (
                not report["settings"].get("no_relay")
                and j % 2
                and lead
                and not locked.intersection((8, 10))
                and not parts[10][b]
            ):
                end = max(lead)
                if end.start >= base + 720:
                    lead.remove(end)
                    parts[10][b].append(
                        replace(
                            end,
                            channel=5,
                            pitch=end.pitch - 12 if end.pitch >= 68 else end.pitch + 12,
                            velocity=max(40, end.velocity - 12),
                        )
                    )
                    answers.append(b + 1)
            if (repeat or (drop and j >= 4)) and 3 not in locked:
                hats = parts[3][b]
                if style == "break" and j % 4 < 2:
                    hats[:] = hats[::2]
                elif hats and j % 4 == 2:
                    hit = hats[-1]
                    hats[:] = [n for n in hats if n.start < base + 1440]
                    hats.extend(
                        replace(
                            hit,
                            start=base + 1440 + k * 80,
                            end=base + 1500 + k * 80,
                            velocity=56 + k * 7,
                        )
                        for k in range(6)
                    )
    out = copy.deepcopy(song)
    for i, t in enumerate(out.tracks):
        if i in locked or not i:
            continue
        notes = sorted(n for bar in parts[i] for n in bar)
        for lo, hi in gaps:
            notes = [
                replace(n, end=lo) if n.start < lo < n.end else n
                for n in notes
                if not lo <= n.start < hi
            ]
        if i in (3, 8, 10):
            for k in range(len(notes) - 1):
                if notes[k].start < notes[k + 1].start < notes[k].end:
                    notes[k] = replace(notes[k], end=notes[k + 1].start)
        t.notes = notes
    return out, dict(recalls=recalls, answers=answers, rests=gaps)


def audition(song, report, args, first):
    from .perform import render
    from .producer_audio import Engine, Model, Project, measure, mix_for

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "preview"
        render(copy.deepcopy(song), copy.deepcopy(report), path, args.feel, args.swing, args.sound)
        file = path / "track.bard"
        engine = Engine(Project.load(file), mix_for(json.loads(file.read_bytes())))
        engine.attach(file)
        engine.seek(first * BAR)
        stop = round((first + 2) * BAR * engine.factor)
        blocks = []
        while engine.frame < stop:
            blocks.append(engine.pull(min(1024, stop - engine.frame)))
        return Model().score(measure(np.concatenate(blocks)))


def choose(song, report, args):
    if (
        getattr(args, "genre", None) not in KEYS
        or not hasattr(args, "evolution")
        or args.context
        or args.legacy46
        or args.legacy47
        or args.drop_mode == "off"
        or args.legacy48
        or args.evolution == "off"
    ):
        return song
    drops = [s["first_bar"] - 1 for s in report["sections"] if s["name"] == "Drop"]
    if not drops or len(song.tracks) < 11:
        return song
    params = load(args.evolution_profile or DEFAULT)
    bars = len(report["chart"])
    weak = repetitive(grid(song, bars))
    windows = [
        b
        for s in report["sections"]
        if s["name"] in ("Verse", "Drop")
        for b in range(s["first_bar"] - 1, s["first_bar"] - 1 + s["bars"] - 3, 4)
    ]
    if not windows:
        return song
    first = (
        drops[1]
        if len(drops) > 1
        else drops[0]
        + max(0, next(s["bars"] for s in report["sections"] if s["name"] == "Drop") - 4)
    )
    scores = {}
    versions = {}
    for style in ("dialog", "break"):
        candidate, details = develop(song, report, style, weak)
        x = grid(candidate, bars)
        value = float(np.mean([predict(params, x[b : b + 4], args.genre) for b in windows]))
        audio = audition(candidate, report, args, first) if args.evolution == "auto" else None
        scores[style] = dict(phrase=value, audio=audio, total=value + 0.08 * (audio or 0))
        versions[style] = (candidate, details)
    selected = max(scores, key=lambda k: scores[k]["total"])
    result, details = versions[selected]
    report["evolution49"] = dict(
        selected=selected,
        scores=scores,
        similar_bars=sorted(b + 1 for b in weak),
        audition_bar=first + 1 if args.evolution == "auto" else None,
        custom=bool(args.evolution_profile),
        **details,
    )
    for s in report["sections"]:
        lo = (s["first_bar"] - 1) * BAR
        s["notes"] = {
            t.name: sum(lo <= n.start < lo + s["bars"] * BAR for n in t.notes)
            for t in result.tracks[1:]
        }
    return result
