"""Local MIDI style statistics and decoding priors. No note sequences are persisted."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median

from .core import Project, Track, read_midi
from .score_review import grid, harmony

BAR = 1920


def load_song(path):
    song = Project.load(path) if path.suffix.lower() == ".bard" else read_midi(path)
    if any(
        e["type"] == "time_signature" and (e["numerator"], e["denominator"]) != (4, 4)
        for t in song.tracks
        for e in t.events
    ):
        raise ValueError("Поддерживается размер 4/4.")
    if max(t.length() for t in song.tracks) > song.ppq * 4 * 4096:
        raise ValueError("Предел — 4096 тактов.")
    tracks = [Track("Time")]
    for t in song.tracks:
        for ch in sorted({n.channel for n in t.notes}):
            program = next(
                (
                    e["program"]
                    for e in t.events
                    if e["type"] == "program_change" and e.get("channel") == ch
                ),
                0,
            )
            notes = []
            for n in t.notes:
                if n.channel != ch:
                    continue
                start = round(n.start * 480 / song.ppq)
                notes.append(
                    replace(n, start=start, end=max(start + 1, round(n.end * 480 / song.ppq)))
                )
            role = t.role
            if ch == 9 or t.name.strip().lower() in (
                "kick",
                "snare",
                "hats",
                "percussion",
                "drums",
                "бочка",
                "хэты",
                "ударные",
                "малый барабан",
            ):
                role = "drums"
            elif role == "unknown" and 32 <= program < 40:
                role = "bass"
            tracks.append(Track(t.name, sorted(notes), role=role))
    if len(tracks) == 1:
        raise ValueError("В файле нет нот.")
    tracks[0].end = ((max(t.length() for t in tracks) + BAR - 1) // BAR) * BAR
    return Project(480, tracks)


def lane(track):
    name = track.name.lower()
    if track.role == "bass" or "bass" in name or "бас" in name:
        return 4
    if track.role == "arp" or "arp" in name or "арп" in name:
        return 5
    if track.role in ("chords", "pad") or any(
        k in name for k in ("pad", "chord", "аккорд", "stab")
    ):
        return 6
    if len({n.start for n in track.notes}) < 0.72 * len(track.notes):
        return 6
    if track.role == "unknown" and median(n.pitch for n in track.notes) < 49:
        return 4
    return 7


def drum(p, name=""):
    known = {
        "kick": 0,
        "бочка": 0,
        "snare": 1,
        "малый барабан": 1,
        "hats": 2,
        "хэты": 2,
        "percussion": 3,
    }
    if name.strip().lower() in known:
        return known[name.strip().lower()]
    return 0 if p in (35, 36) else 1 if p in (37, 38, 39, 40) else 2 if p in (42, 44, 46) else 3


def extract(song):
    bins, _ = grid(song)
    _, scale, chords = harmony(bins)
    roots = [0] * 12
    moves = [0] * 12
    prev = None
    for name, pcs in chords:
        if not scale or name in ("?", "—") or len(pcs) != 3:
            prev = None
            continue
        root = pcs[0]
        roots[(root - scale[0]) % 12] += 1
        if prev is not None and prev != root:
            moves[(root - prev) % 12] += 1
        prev = root
    intervals = [0] * 25
    fallback = [0] * 25
    explicit = [0] * 25
    hits = [defaultdict(set) for _ in range(8)]
    for t in song.tracks[1:]:
        if not t.notes:
            continue
        part = lane(t) if t.role != "drums" else None
        name = t.name.lower()
        if t.role in ("counter", "inner") or any(
            x in name for x in ("countermelody", "inner voice", "контрмелод")
        ):
            continue
        target = (
            explicit
            if t.role == "lead" or any(x in name for x in ("lead", "мелоди", "melody"))
            else intervals
        )
        line = {}
        for n in t.notes:
            b, step = divmod((n.start + 60) // 120, 16)
            hits[part if part is not None else drum(n.pitch, t.name)][b].add(step)
            if part == 7 and t.role not in ("inner", "counter"):
                line[b * 16 + step] = max(n.pitch, line.get(b * 16 + step, 0))
        # Fall back to the upper voice of piano chords for polyphonic sketches.
        if part == 6 and t.role == "unknown":
            target = fallback
            for n in t.notes:
                tick = (n.start + 60) // 120
                line[tick] = max(n.pitch, line.get(tick, 0))
        voice = sorted(line.items())
        for (a, p), (b, q) in zip(voice, voice[1:]):
            if b - a <= 16:
                target[12 + max(-12, min(12, q - p))] += 1
    intervals = explicit if sum(explicit) else intervals if sum(intervals) else fallback
    groove = [
        [sum(slot in frame for frame in group.values()) for slot in range(16)] for group in hits
    ]
    return dict(
        intervals=intervals,
        roots=roots,
        moves=moves,
        groove=groove,
        active=[len(group) for group in hits],
        bars=len(bins),
        notes=sum(len(t.notes) for t in song.tracks),
    )


def profile(paths):
    files = list(dict.fromkeys(Path(f).resolve() for f in paths))
    if not 1 <= len(files) <= 64:
        raise ValueError("Выберите от 1 до 64 файлов.")
    from .style_encoder import describe, encode, timeline

    samples = []
    result = None
    for path in files:
        try:
            song = load_song(path)
            data = extract(song)
            samples.append(describe(timeline(song)))
        except Exception as error:
            raise ValueError(f"{path.name} · {error}") from error
        if result is None:
            result = data
        else:
            for field in ("roots", "moves", "intervals", "active"):
                result[field] = [a + b for a, b in zip(result[field], data[field], strict=True)]
            for lane_id, counts in enumerate(data["groove"]):
                for step, n in enumerate(counts):
                    result["groove"][lane_id][step] += n
            for field in ("bars", "notes"):
                result[field] += data[field]
    return dict(version=1, files=len(files), encoder=encode(samples), **result)


def contrast(counts):
    # Smooth small samples and keep the model in control for rare events.
    avg = sum(counts) / len(counts)
    return [max(-1.5, min(2.5, math.log((v + 1.5) / (avg + 1.5)))) for v in counts]


class Personal:
    def __init__(self, data, melody, harmony, rhythm, expression=None):
        self.expression = None
        if expression and any(expression) and data.get("encoder"):
            from .style_encoder import Expression

            self.expression = Expression(data["encoder"], *expression)
        if data["version"] != 1 or not all(0 <= x <= 1 for x in (melody, harmony, rhythm)):
            raise ValueError("Некорректный профиль стиля.")
        # The composer already tends to repeat pitches. Model that decision
        # separately instead of treating unison as one of 25 equal choices.
        counts = data["intervals"]
        changed = sum(counts) - counts[12]
        moving = contrast(counts[:12] + counts[13:])
        repeat = math.log((counts[12] + 2) / (changed + 2))
        moving.insert(12, max(-3, min(2, repeat)))
        self.intervals = [melody * x for x in moving]
        self.repeat_target = (counts[12] + 1) / (sum(counts) + 2)
        self.feedback = melody * min(1, sum(counts) / 16)
        self.roots = [harmony * 1.25 * x for x in contrast(data["roots"])]
        self.moves = [harmony * 1.45 * x for x in contrast(data["moves"])]
        self.groove = [[0.0] * 8 for _ in range(16)]
        for i, hits in enumerate(data["groove"]):
            bars = data["active"][i]
            if not bars:
                continue
            mean = sum(hits) / 16
            for j, n in enumerate(hits):
                log_odds = math.log((n + 1) / (bars - n + 1)) - math.log(
                    (mean + 1) / (bars - mean + 1)
                )
                self.groove[j][i] = rhythm * max(-3.0, min(3.0, log_odds)) * (bars / (bars + 2))
        self.attacks = [max(self.groove[2 * j][7], self.groove[2 * j + 1][7]) for j in range(8)]

    def interval(self, delta):
        return self.intervals[12 + max(-12, min(12, delta))]

    def repeat_adjustment(self, phrase):
        # Compensate if the decoder has already exceeded the source repeat rate.
        if len(phrase) < 3 or not self.feedback:
            return 0.0
        observed = sum(a[1] == b[1] for a, b in zip(phrase, phrase[1:])) / (len(phrase) - 1)
        run = 0
        for _, p, _ in reversed(phrase):
            if p != phrase[-1][1]:
                break
            run += 1
        limit = max(2, min(8, round(1 / (1 - self.repeat_target))))
        return -self.feedback * (
            6 * max(0, observed - self.repeat_target) + 1.6 * max(0, run - limit)
        )

    def chord(self, previous, current):
        return self.roots[current % 12] + self.moves[(current - previous) % 12]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = profile(json.loads(args.request.read_text(encoding="utf8")))
    args.output.write_text(json.dumps(data), encoding="utf8")
