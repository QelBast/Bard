"""CPU arrangement preferences and track preservation for Studio rebuilds."""

import json
from collections import defaultdict
from dataclasses import replace

import numpy as np

from .core import Note, Project
from .groove import SECTIONS
from .guide import extract

BAR = 1920


class Pins:
    def __init__(self, path, bars, parts):
        self.data = json.loads(path.read_text(encoding="utf8"))
        self.song = Project.load(path)
        self.ids = self.data.get("pinned", [])
        if (
            self.song.ppq != 480
            or len(self.song.tracks) != len(parts) + 1
            or not self.ids
            or any(type(i) is not int or not 1 <= i <= len(parts) for i in self.ids)
            or any(
                (t.name, t.role) != (name, role) or t.length() > bars * BAR
                for t, (name, _, _, role) in zip(self.song.tracks[1:], parts, strict=True)
            )
        ):
            raise ValueError(
                "Для закрепления нужен проект Bard с 11 стандартными партиями и прежней длиной."
            )
        subset = Project(480, [self.song.tracks[0], *[self.song.tracks[i] for i in self.ids]])
        self.sections, self.guide = extract(subset, None, bars)
        self.lead = next(
            (self.song.tracks[i] for i in self.ids if self.song.tracks[i].role == "lead"), None
        )
        self.bass = next(
            (self.song.tracks[i] for i in self.ids if self.song.tracks[i].role == "bass"), None
        )
        self.kick = next(
            (self.song.tracks[i] for i in self.ids if self.song.tracks[i].name == "Kick"), None
        )

    def restore(self, song):
        for i in [0, *self.ids]:
            track = self.song.tracks[i]
            song.tracks[i] = replace(track, notes=list(track.notes), events=list(track.events))
        song.pickup = self.song.pickup

    def save(self, path):
        # Preserve Studio-only state that is deliberately excluded from DSP.
        out = json.loads(path.read_text(encoding="utf8"))
        out["pinned"] = self.ids
        for i in self.ids:
            out["tracks"][i] = self.data["tracks"][i]
        out["studio_mix"] = {
            str(i): self.data["studio_mix"][str(i)]
            for i in self.ids
            if str(i) in self.data.get("studio_mix", {})
        }
        if self.lead:
            out.pop("hook_composer", None)
        path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf8")


def restore_pins(song, report):
    if report.get("_pins"):
        report["_pins"].restore(song)


class ArrangementLearner:
    """Learn section/part-specific edit deltas, retaining four-bar position."""

    def __init__(self, profile, genre):
        self.strength = profile["strength"] / 100
        if (
            profile["version"] != 1
            or not 0 <= self.strength <= 1
            or len(profile["examples"]) > 4096
        ):
            raise ValueError("Несовместимый профиль аранжировки.")
        rows = [r for r in profile["examples"] if r["genre"] == genre]
        self.sounds = (
            {
                str(s["track"]): s["instrument"]
                for s in profile.get("sounds", [])
                if s["genre"] == genre
                and s["instrument"]
                in (
                    "auto",
                    "keys",
                    "bell",
                    "pluck",
                    "bass",
                    "sub",
                    "neural",
                    "growl",
                    "wobble",
                    "808",
                    "reese",
                    "lead",
                    "counter",
                    "pad",
                    "arp",
                    "chords",
                    "drums",
                )
                and 1 <= s["track"] <= 11
            }
            if self.strength
            else {}
        )
        self.form = (
            next((f["sections"] for f in profile.get("forms", []) if f["genre"] == genre), [])
            if self.strength
            else []
        )
        self.count = len(rows)
        self.predictions = {}
        if not rows or not self.strength:
            return
        groups = defaultdict(list)
        for r in rows:
            key = r["track"], r["section"], r["phase"]
            v = np.asarray(r["delta"], dtype=float)
            if (
                v.shape != (20,)
                or not np.isfinite(v).all()
                or np.max(abs(v)) > 4
                or not 1 <= key[0] <= 11
                or key[1] not in SECTIONS
                or not 0 <= key[2] < 4
            ):
                raise ValueError("Некорректные данные профиля.")
            groups[key].append(v)
        # Shared nonlinear hidden layer; each observed cell has its own
        # residual so an edit in a drop never mutes an untouched verse.
        x = np.zeros((len(groups), 11 + len(SECTIONS) + 4 + 1))
        for i, (track, section, phase) in enumerate(groups):
            x[i, [track - 1, 11 + SECTIONS.index(section), 18 + phase, -1]] = 1
        y = np.array([np.mean(g, axis=0) for g in groups.values()])
        rng = np.random.default_rng(240)
        w = rng.normal(0, 0.3, (x.shape[1], 32))
        v = np.zeros((32, 20))
        for _ in range(80):
            h = np.tanh(x @ w)
            error = (h @ v - y) / len(x)
            dw = x.T @ ((error @ v.T) * (1 - h * h))
            v -= 0.15 * (h.T @ error + 0.003 * v)
            w -= 0.15 * dw
        pred = np.tanh(x @ w) @ v
        self.predictions = {
            k: self.strength * (0.65 * t + 0.35 * p)
            for k, t, p in zip(groups, y, pred, strict=True)
        }

    def plan(self, bars):
        if not self.form or sum(s["bars"] for s in self.form) != bars:
            return None
        plan = []
        first = 1
        for s in self.form:
            if s["name"] not in SECTIONS or not 4 <= s["bars"] <= 256 or s["bars"] % 4:
                raise ValueError("Проверьте сохранённые секции.")
            plan.append(dict(name=s["name"], bars=s["bars"], first_bar=first))
            first += s["bars"]
        return plan

    def apply(self, song, report):
        pins = report.get("_pins")
        hook = report.get("hook_composer") or {}
        protected = hook.get("bar", 0) - 1
        report["learned_sounds"] = {
            k: v for k, v in self.sounds.items() if not pins or int(k) not in pins.ids
        }
        changed = 0
        for i, t in enumerate(song.tracks[1:], 1):
            if pins and i in pins.ids:
                continue
            by_bar = defaultdict(list)
            for n in t.notes:
                by_bar[n.start // BAR].append(n)
            for section in report["sections"]:
                start = section["first_bar"] - 1
                for offset in range(section["bars"]):
                    bar = start + offset
                    delta = self.predictions.get((i, section["name"], offset % 4))
                    if delta is None or (
                        t.role == "lead" and protected >= 0 and protected <= bar < protected + 4
                    ):
                        continue
                    notes = by_bar[bar]
                    new = edit_bar(notes, bar, delta, t, report["chart"][bar])
                    if new != notes:
                        changed += 1
                        by_bar[bar] = new
            t.notes = sorted(n for line in by_bar.values() for n in line)
        report["arrangement_learning"] = dict(
            examples=self.count, changed_bars=changed, strength=self.strength
        )


def edit_bar(notes, bar, delta, track, chord):
    density, velocity, gate, register = delta[:4]
    emphasis = delta[4:]
    start = bar * BAR

    def slot(n):
        return min(15, round((n.start - start) / 120))

    # Tune velocity, note lengths and octaves without changing pitch classes.
    shift = 0 if track.role == "drums" else 12 * round(float(np.clip(register, -1, 1)))
    out = []
    for n in notes:
        p = n.pitch + shift
        stop = min(
            start + BAR,
            n.start + max(1, round((n.end - n.start) * float(np.clip(1 + gate, 0.25, 2)))),
        )
        out.append(
            replace(
                n,
                velocity=int(np.clip(n.velocity + round(velocity * 48), 1, 127)),
                end=stop,
                pitch=p if 0 <= p <= 127 else n.pitch,
            )
        )
    target = max(0, min(48, round(len(notes) + density * max(len(notes), 1))))
    if density <= -0.97:
        target = 0
    if target < len(out):
        out = sorted(out, key=lambda n: (-emphasis[slot(n)], slot(n) % 4, -n.velocity, n.start))[
            :target
        ]
    elif target > len(out):
        drums = {"Kick": 36, "Snare": 38, "Hats": 42, "Percussion": 45}
        channel = next((e["channel"] for e in track.events if e["type"] == "program_change"), 9)
        root = next(
            (
                p
                for p in range(
                    {"bass": 32, "inner": 48, "counter": 60, "lead": 70}.get(track.role, 60), 100
                )
                if p % 12 == chord[0]
            ),
            60,
        )
        for j in sorted(range(16), key=lambda j: (-emphasis[j], j % 4, j)):
            if len(out) >= target:
                break
            if any(slot(n) == j for n in out):
                continue
            tick = start + j * 120
            pitch = drums.get(track.name, root)
            if track.role in ("chords", "pad"):
                length = 960 if track.role == "pad" else 240
                for pc in chord[:3]:
                    out.append(
                        Note(
                            tick,
                            min(tick + length, start + BAR),
                            root + (pc - root) % 12,
                            76,
                            channel,
                        )
                    )
            else:
                out.append(Note(tick, tick + 95, pitch, 82, channel))
    # Edits with equal density can still move a rhythmic accent.
    if track.role == "drums" and target == len(notes):
        for src, dest in zip(np.flatnonzero(emphasis < -0.45), np.flatnonzero(emphasis > 0.45)):
            if not any(slot(n) == dest for n in out):
                tick = start + int(dest) * 120
                out = [
                    replace(n, start=tick, end=min(tick + n.end - n.start, start + BAR))
                    if slot(n) == src
                    else n
                    for n in out
                ]
    result = []
    ends = {}
    for n in sorted(out, reverse=True):
        key = n.pitch if track.role in ("chords", "pad", "drums") else None
        stop = min(n.end, ends.get(key, start + BAR))
        if stop > n.start:
            result.append(replace(n, end=stop))
        ends[key] = n.start
    return result[::-1]
