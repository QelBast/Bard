"""Section-aware production planning using post-FX stems and a final full render."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .core import Project
from .live import BLOCK, Engine
from .producer_audio import BAR, NAMES, SPREAD, Model, changes, measure, mix_for, write_clip

OFFSETS = {
    "Intro": -6,
    "Verse": -2,
    "Build": -2,
    "Chorus": 0,
    "Drop": 1,
    "Breakdown": -5,
    "Outro": -6,
}
LABELS = {
    "Intro": "Вступление",
    "Verse": "Куплет",
    "Build": "Разгон",
    "Chorus": "Припев",
    "Drop": "Дроп",
    "Breakdown": "Брейк",
    "Outro": "Финал",
}


def groups(song):
    end = song.tracks[0].end
    marks = {0: ""}
    for event in song.tracks[0].events:
        if event["type"] == "marker" and 0 <= event["time"] < end and event["time"] % BAR == 0:
            marks[event["time"]] = event["text"]
    starts = sorted(marks)
    for a, b in zip(starts, starts[1:] + [end]):
        for tick in range(a, b, 2 * BAR):
            yield tick, min(b, tick + 2 * BAR), marks[a]


def target(model, name):
    center = model.target.copy()
    center[0] += OFFSETS.get(name, 0)
    if name in model.sections:
        center = 0.25 * center + 0.75 * model.sections[name]
    return center


def assess(model, audio, goal):
    x = measure(audio)
    if x is None:
        return None
    return model.score(x - goal + model.target), x, float(np.max(abs(audio)))


def choices(song, channels, pinned, x, goal):
    eligible = {
        k
        for k, c in channels.items()
        if int(k) not in pinned
        and not c.get("plugins")
        and not c.get("frozen")
        and c["level"] > 0
        and not c["curves"].get("level")
        and song.tracks[int(k)].notes
    }
    if not eligible:
        return
    low, high, side = ((goal - x) / SPREAD)[2:]
    volume = np.clip((goal[0] - x[0]) * 1.08, -3, 3)

    def balance(k):
        role = song.tracks[int(k)].role
        return {
            "bass": low * 3,
            "drums": high * 2,
            "lead": high * 0.7 + side,
            "chords": side + high * 0.7,
            "pad": side * 2,
            "arp": high,
        }.get(role, 0)

    def scale(delta):
        return {
            k: round(
                float(
                    np.clip(channels[k]["level"] * 10 ** (np.clip(delta(k), -4, 4) / 20), 1, 120)
                ),
                2,
            )
            for k in eligible
        }

    for name, fn in [
        ("Уровень", lambda k: volume),
        ("Спектр", lambda k: volume + balance(k)),
        ("Контраст", lambda k: volume * 0.45 + balance(k) * 1.7),
        (
            "Передний план",
            lambda k: (
                volume
                + {"lead": 2.7, "arp": -2.5, "chords": -2, "pad": 1, "bass": -1}.get(
                    song.tracks[int(k)].role, 0
                )
            ),
        ),
        (
            "Ритм",
            lambda k: (
                volume
                + {"drums": 3, "bass": -2, "lead": 1, "arp": -1.5}.get(song.tracks[int(k)].role, 0)
            ),
        ),
        (
            "Пространство",
            lambda k: (
                volume
                + {"pad": 3.5, "chords": 2, "arp": -2, "bass": -2, "counter": 1.5}.get(
                    song.tracks[int(k)].role, 0
                )
            ),
        ),
    ]:
        yield name, scale(fn)


def windows(song, path, channels, collect):
    engine = Engine(song, channels)
    engine.attach(path)
    engine.seek(0)
    for start, end, name in groups(song):
        last = round(end * engine.factor)
        chunks = []
        layers = {k: [] for k in channels} if collect else {}
        while engine.frame < last:
            taps = {} if collect else None
            chunks.append(engine.pull(min(BLOCK, last - engine.frame), taps))
            for key in layers:
                layers[key].append(taps[key])
        yield (
            start,
            end,
            name,
            np.concatenate(chunks),
            {k: np.concatenate(v, axis=1).T for k, v in layers.items()},
        )


def plan(song, path, channels, pinned, model):
    rows = []
    attempts = 0
    clip = None
    lowest = float("inf")
    for start, end, name, audio, stems in windows(song, path, channels, True):
        goal = target(model, name)
        original = assess(model, audio, goal)
        if original is None:
            continue
        score, x, peak = original
        options = [("Исходный", {}, score)]
        seen = set()
        for label, levels in choices(song, channels, pinned, x, goal):
            key = tuple(sorted(levels.items()))
            if key in seen:
                continue
            seen.add(key)
            mix = np.zeros_like(audio)
            for k, signal in stems.items():
                mix += signal * (levels[k] / channels[k]["level"] if k in levels else 1)
            trial = assess(model, np.tanh(mix * 0.72) * (31000 / 32768), goal)
            attempts += 1
            if trial and trial[0] > score + 0.12 and trial[2] <= max(0.91, peak):
                options.append((label, levels, trial[0]))
        if score < lowest:
            clip = audio
            lowest = score
        rows.append(
            dict(
                start=start,
                end=end,
                name=name,
                score=score,
                x=x,
                peak=peak,
                options=options,
                goal=goal,
            )
        )
    if not rows:
        raise ValueError("В миксе нет слышимого сигнала")
    return rows, clip, attempts


def path_levels(rows, channels):
    # Choose the best sequence, penalising abrupt changes within a section.
    history = []
    previous = [("", {}, 0)]
    scores = [0.0]
    for i, r in enumerate(rows):
        costs = []
        links = []
        for _, levels, quality in r["options"]:
            totals = []
            for j, (_, prev, _) in enumerate(previous):
                jump = sum(
                    abs(levels.get(k, c["level"]) - prev.get(k, c["level"]))
                    for k, c in channels.items()
                ) / len(channels)
                penalty = 0.045 if i and rows[i - 1]["name"] == r["name"] else 0.012
                totals.append(scores[j] + quality - penalty * jump)
            links.append(int(np.argmax(totals)))
            costs.append(max(totals))
        history.append(links)
        previous = r["options"]
        scores = costs
    pos = int(np.argmax(scores))
    for r, links in zip(reversed(rows), reversed(history)):
        r["choice"], r["levels"], _ = r["options"][pos]
        pos = links[pos]
    result = copy.deepcopy(channels)
    for k, ch in result.items():
        level = ch["level"]
        if not any(r["levels"].get(k, level) != level for r in rows):
            continue
        points = {0: level}
        for i, r in enumerate(rows):
            a, b = r["start"], r["end"]
            v = r["levels"].get(k, level)
            if i == 0 or rows[i - 1]["end"] != a:
                points[a] = level
            points[a + 120] = v
            points[b - 121] = v
            if i == len(rows) - 1 or rows[i + 1]["start"] != b:
                points[b - 1] = level
        ch["curves"]["level"] = [[t, v] for t, v in sorted(points.items())]
    return result


def analyze(path, out, profile=None, routing=None):
    if routing is None and (out / "track.bard").exists():
        raise FileExistsError("Выберите новую папку для результата")
    model = Model(profile)
    doc = json.loads(path.read_text(encoding="utf8"))
    song = Project.load(path)
    if song.ppq != 480 or song.tracks[0].end % BAR:
        raise ValueError("Требуется проект Studio 4/4")
    channels = mix_for(doc) if routing is None else routing
    if routing is None:
        for key, c in doc.get("studio_mix", {}).items():
            if c.get("plugins") and key in channels:
                raise ValueError("Для проекта с VST3 запустите анализ в Studio")
    if not channels:
        raise ValueError("Включите слышимые дорожки")
    rows, clip, attempts = plan(song, path, channels, doc.get("pinned", []), model)
    winner = path_levels(rows, channels)
    weak = min(rows, key=lambda r: r["score"])
    trial = {}
    preview = clip
    if winner != channels:
        for a, b, name, audio, _ in windows(song, path, winner, False):
            quality = assess(model, audio, target(model, name))
            if quality:
                trial[a] = quality
            if a == weak["start"]:
                preview = audio
    before = float(np.mean([r["score"] for r in rows]))
    safe = len(trial) == len(rows) and all(
        r["start"] in trial
        and trial[r["start"]][0] >= r["score"] - 1
        and trial[r["start"]][2] <= max(0.92, r["peak"] + 0.002)
        for r in rows
    )
    accepted = (
        safe
        and trial[weak["start"]][0] >= weak["score"]
        and np.mean([q[0] for q in trial.values()]) > before + 0.05
    )
    if not accepted:
        winner = channels
        preview = clip
    issues = []
    for r in sorted(rows, key=lambda r: r["score"]):
        x, goal = r["x"], r["goal"]
        j = int(np.argmax(abs(x - goal) / SPREAD))
        label = LABELS.get(r["name"], "Секция")
        decision = r["choice"] if accepted else "Исходный"
        issues.append(
            dict(
                first=r["start"] // BAR + 1,
                last=r["end"] // BAR,
                issue=f"{label} · {NAMES[j]} {'↓' if x[j] < goal[j] else '↑'} · {decision}",
                before=round(r["score"], 2),
                after=round(trial[r["start"]][0] if accepted else r["score"], 2),
            )
        )
    after = float(np.mean([q[0] for q in trial.values()])) if accepted else before
    report = dict(
        before=round(before, 2),
        after=round(after, 2),
        title="Баланс по секциям" if accepted else "Оставить исходник",
        issues=issues,
        changes=changes(channels, winner),
        windows=len(rows),
        attempts=attempts,
    )
    out.mkdir(parents=True, exist_ok=True)
    write_clip(out / "a.wav", clip)
    write_clip(out / "b.wav", preview)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    if routing is None:
        for change in report["changes"]:
            doc["tracks"][change["index"]].setdefault("curves", {})["level"] = change["curve"]
        if (out / "track.bard").resolve() == path.resolve():
            raise ValueError("Выберите другую папку")
        (out / "track.bard").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("project", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--routing", type=Path)
    args = p.parse_args()
    analyze(
        args.project,
        args.out,
        args.profile,
        json.loads(args.routing.read_text(encoding="utf8")) if args.routing else None,
    )
