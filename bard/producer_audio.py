"""Bounded-memory render analysis for Studio. Never load plug-ins from a project."""

import argparse
import copy
import json
import wave
from pathlib import Path

import numpy as np

from .core import Project
from .live import RATE, Engine

SCHEMA = "bard.producer/1"
TARGET = np.array([-16, 12, 0.34, 0.065, 0.12])
SPREAD = np.array([5, 6, 0.24, 0.09, 0.24])
NAMES = ["уровень", "динамика", "низ", "верх", "стерео"]
BAR = 1920
QUIET = {"Intro", "Outro", "Breakdown"}


def focus_windows(rows):
    active = [r for r in rows if r["section"] not in QUIET]
    return sorted(active or rows, key=lambda r: r["score"])[: min(4, max(1, len(rows) // 5))]


def measure(audio, rate=RATE):
    x = np.asarray(audio, dtype="f")
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    if not np.isfinite(peak + rms):
        raise ValueError("Некорректный сигнал")
    if rms < 1e-4:
        return None
    length = 2048
    frames = x[: len(x) // length * length].reshape(-1, length, x.shape[1])
    if not len(frames):
        return None
    power = (abs(np.fft.rfft(frames * np.hanning(length)[None, :, None], axis=1)) ** 2).sum(
        axis=(0, 2)
    )
    power /= max(power.sum(), 1e-10)
    hz = np.fft.rfftfreq(length, 1 / rate)
    side = np.sqrt(np.mean((x[:, 0] - x[:, -1]) ** 2)) / (2 * rms)
    return np.array(
        [
            20 * np.log10(rms),
            20 * np.log10(peak / rms),
            power[hz < 160].sum(),
            power[hz >= 4500].sum(),
            side,
        ]
    )


class Model:
    def __init__(self, path=None):
        path = path or Path(__file__).with_name("producer30.json")
        if path.stat().st_size > 65536:
            raise ValueError("Слишком большой профиль Producer")
        data = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise ValueError("Проверьте версию профиля Producer")

        def matrix(key, shape):
            a = np.asarray(data.get(key), dtype=float)
            if a.shape != shape or not np.isfinite(a).all() or np.max(abs(a)) > 30:
                raise ValueError("Повреждён профиль Producer")
            return a

        self.target = matrix("target", (5,))
        if np.any(abs(self.target - TARGET) > SPREAD * 1.1):
            raise ValueError("Цель вне границ Producer")
        self.sections = {}
        sections = data.get("sections40", {})
        if not isinstance(sections, dict) or len(sections) > 16:
            raise ValueError("Проверьте секции профиля")
        for name, values in sections.items():
            center = np.asarray(values, dtype=float)
            if (
                center.shape != (5,)
                or not np.isfinite(center).all()
                or np.any(abs(center - TARGET) > SPREAD * 1.25)
            ):
                raise ValueError("Проверьте цель секции")
            self.sections[name] = center
        self.w = matrix("w", (5, 12))
        self.b = matrix("b", (12,))
        self.v = matrix("v", (12,))
        self.c = matrix("c", (1,))[0]

    def score(self, x):
        if x is None:
            return 0.0
        distance = np.clip(np.abs((x - self.target) / SPREAD), 0, 4)
        logit = np.tanh(distance @ self.w + self.b) @ self.v + self.c
        return float(100 / (1 + np.exp(-np.clip(logit, -20, 20))))


def mix_for(doc):
    # Portable CLI and tests. Native plug-ins are deliberately excluded.
    result = {}
    for i, t in enumerate(doc["tracks"][1:], 1):
        m = doc.get("studio_mix", {}).get(str(i), {})
        sample = m.get("sample") or {}
        cfg = {k: m.get(k, 0) for k in ("low", "mid", "high", "compression", "pan", "echo")}
        cfg.update(
            level=m.get("level", 85),
            instrument=m.get("instrument", "auto"),
            root=sample.get("root", 60),
            one_shot=sample.get("one_shot", False),
            curves={
                k: [[p["tick"], p["value"]] for p in points]
                for k, points in t.get("curves", {}).items()
            },
        )
        result[str(i)] = cfg
    return result


def scan(song, path, channels, model, capture=None):
    engine = Engine(song, channels)
    engine.attach(path)
    engine.seek(0)
    end = max(t.end for t in song.tracks)
    marks = sorted((e["time"], e["text"]) for e in song.tracks[0].events if e["type"] == "marker")
    result = []
    preview = None
    lowest = (True, float("inf"))
    for tick in range(0, end, 2 * BAR):
        until = min(tick + 2 * BAR, end)
        frame = round(until * engine.factor)
        blocks = []
        while engine.frame < frame:
            blocks.append(engine.pull(min(1024, frame - engine.frame)))
        audio = np.concatenate(blocks)
        x = measure(audio)
        if capture == tick:
            preview = audio
        if x is not None:
            section = next((v for t, v in reversed(marks) if t <= tick), "")
            offset = {
                "Intro": -7,
                "Outro": -7,
                "Breakdown": -5,
                "Build": -2,
                "Verse": -2,
                "Drop": 1,
            }.get(section, 0)
            x[0] -= offset
            rating = model.score(x)
            priority = (section in QUIET, rating)
            if capture is None and priority < lowest:
                preview, lowest = audio, priority
            result.append(dict(start=tick, end=until, x=x, score=rating, section=section))
    return result, preview


def proposals(song, channels, pinned, rows, model):
    editable = {
        i
        for i, c in channels.items()
        if int(i) not in pinned and not c.get("frozen") and not c.get("plugins") and c["level"] > 0
    }
    if not editable:
        return
    center = np.median([r["x"] for r in rows], axis=0)
    delta = (model.target - center) / SPREAD
    weak = focus_windows(rows)
    # Local envelopes are confined to the measured windows. Leave existing lanes intact.
    local = copy.deepcopy(channels)
    for i in editable:
        c = local[i]
        if c["curves"].get("level"):
            continue
        t = song.tracks[int(i)]
        points = []
        for r in weak:
            if r["section"] in QUIET:
                continue
            a, b = r["start"], r["end"]
            if not any(n.start < b and n.end > a for n in t.notes):
                continue
            deviation = r["x"][0] - center[0]
            correction = -0.58 * deviation
            if t.role == "bass":
                correction += np.clip((model.target[2] - r["x"][2]) * 8, -2.5, 2.5)
            elif t.role in ("arp", "lead", "counter"):
                correction += np.clip((model.target[3] - r["x"][3]) * 14, -1.5, 1.5)
            db = np.clip(correction, -3, 3)
            if abs(db) < 0.6:
                continue
            level = c["level"]
            v = round(min(120, level * 10 ** (db / 20)), 2)
            points.extend([[a, level], [a + 240, v], [b - 241, v], [b - 1, level]])
        if points:
            c["curves"]["level"] = sorted(points)
    if local != channels:
        yield "Баланс фрагментов", local
    # Audition a focused alternative even when broad EQ would hurt other sections.
    targeted = copy.deepcopy(local)
    for i in editable:
        t = song.tracks[int(i)]
        if not t.notes:
            continue
        c = targeted[i]
        if t.role == "bass" and abs(delta[2]) > 0.25:
            c["low"] = int(np.clip(c["low"] + round(np.clip(delta[2] * 4, -5, 5)), -12, 12))
            if c["instrument"] != "sample":
                c["instrument"] = "sub" if delta[2] > 0 else "growl" if delta[3] > 0.3 else "reese"
        if t.role in ("arp", "lead") and abs(delta[3]) > 0.22:
            c["high"] = int(np.clip(c["high"] + round(np.clip(delta[3] * 3, -3, 3)), -12, 12))
    if targeted != local:
        yield "Бас и яркость", targeted
    for replace in (False, True):
        trial = copy.deepcopy(local)
        for i in editable:
            t = song.tracks[int(i)]
            c = trial[i]
            if not t.notes:
                continue
            if replace and c["instrument"] != "sample":
                sounds = {
                    "bass": "sub" if delta[2] > 0.1 else "reese" if delta[3] > 0 else "bass",
                    "lead": "pluck" if delta[3] > 0 else "keys",
                    "arp": "bell" if delta[3] > 0 else "pluck",
                    "pad": "pad",
                    "chords": "chords",
                    "counter": "counter",
                }
                if t.role in sounds:
                    c["instrument"] = sounds[t.role]
            if not channels[i]["curves"].get("level"):
                db = float(np.clip(delta[0] * 3, -3, 3))
                if t.role == "bass":
                    db += float(np.clip(delta[2] * 1.5, -1.5, 1.5))
                c["level"] = int(np.clip(round(c["level"] * 10 ** (db / 20)), 1, 120))
                if c["curves"].get("level"):
                    for p in c["curves"]["level"]:
                        p[1] = round(min(120, p[1] * c["level"] / channels[i]["level"]), 2)
            for name, k in (("low", 2), ("high", 3)):
                c[name] = int(
                    np.clip(c.get(name, 0) + round(np.clip(delta[k] * 3, -3, 3)), -12, 12)
                )
            if delta[1] < -0.18:
                c["compression"] = min(100, c.get("compression", 0) + 16)
            if delta[1] > 0.3:
                c["compression"] = max(0, c.get("compression", 0) - 12)
            if t.role in ("lead", "arp", "pad") and not c["curves"].get("echo"):
                c["echo"] = int(np.clip(c["echo"] + (6 if delta[1] < 0 else -5), 0, 100))
        if trial != channels:
            yield ("Новые тембры и обработка" if replace else "Эквалайзер и динамика"), trial


def write_clip(path, audio):
    with wave.open(str(path), "wb") as w:
        w.setparams((2, 2, RATE, 0, "NONE", ""))
        w.writeframes((audio * 32767).astype("<i2").tobytes())


def changes(a, b):
    out = []
    for i, c in b.items():
        old = a[i]
        diff = {
            k: c[k]
            for k in ("level", "instrument", "low", "high", "compression", "echo")
            if c.get(k) != old.get(k)
        }
        if c["curves"].get("level") != old["curves"].get("level"):
            diff["curve"] = [dict(tick=t, value=v) for t, v in c["curves"]["level"]]
        if diff:
            out.append(dict(index=int(i), **diff))
    return out


def analyze(path, out, profile=None, routing=None):
    model = Model(profile)
    doc = json.loads(path.read_text(encoding="utf8"))
    song = Project.load(path)
    if song.ppq != 480 or song.tracks[0].end % BAR:
        raise ValueError("Требуется проект Studio 4/4")
    channels = routing if routing is not None else mix_for(doc)
    if not channels:
        raise ValueError("Включите хотя бы одну дорожку")
    rows, before = scan(song, path, channels, model)
    if not rows:
        raise ValueError("В миксе нет слышимого сигнала")
    weak = focus_windows(rows)
    keys = {r["start"] for r in weak}

    def rating(items):
        return float(np.mean([r["score"] for r in items])), float(
            np.mean([r["score"] for r in items if r["start"] in keys])
        )

    base, local = rating(rows)
    best, focus = base, local
    winner = channels
    title = "Оставить исходник"
    after = rows
    previews = None
    seen = []
    for label, candidate in proposals(song, channels, doc.get("pinned", []), rows, model):
        if candidate in seen:
            continue
        seen.append(candidate)
        trial, audio = scan(song, path, candidate, model, weak[0]["start"])
        if [r["start"] for r in trial] != [r["start"] for r in rows]:
            continue
        score, part = rating(trial)
        if (
            score < base
            or part < local + 0.1
            or any(r["score"] < old["score"] - 5 for r, old in zip(trial, rows))
        ):
            continue
        if (
            score + part > best + focus
            and next(r["score"] for r in trial if r["start"] == weak[0]["start"])
            >= weak[0]["score"]
        ):
            best, focus, winner, title, after, previews = (
                score,
                part,
                candidate,
                label,
                trial,
                audio,
            )
    out.mkdir(parents=True, exist_ok=True)

    write_clip(out / "a.wav", before)
    write_clip(out / "b.wav", previews if previews is not None else before)
    issues = []
    lookup = {r["start"]: r for r in after}
    for r in weak:
        x = r["x"]
        j = int(np.argmax(abs(x - model.target) / SPREAD))
        issues.append(
            dict(
                first=r["start"] // BAR + 1,
                last=r["end"] // BAR,
                issue=NAMES[j] + (" ниже цели" if x[j] < model.target[j] else " выше цели"),
                before=round(r["score"], 2),
                after=round(lookup[r["start"]]["score"], 2),
            )
        )
    report = dict(
        before=round(base, 2),
        after=round(best, 2),
        title=title,
        issues=issues,
        changes=changes(channels, winner),
        windows=len(rows),
        attempts=len(seen),
    )
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("project", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--routing", type=Path)
    a = p.parse_args()
    analyze(
        a.project,
        a.out,
        a.profile,
        json.loads(a.routing.read_text(encoding="utf8")) if a.routing else None,
    )
