"""Lossless note coordinates plus bounded categorical tensors for Bard Small."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction

from .core import Note

GRID = 24
ROLES = (
    "unknown",
    "drums",
    "bass",
    "chords",
    "lead",
    "pad",
    "arp",
    "fx",
    "melody",
    "accompaniment",
)
PAD, BAR, NOTE, MASK, EOS, TEMPO, METER, ONSET, CARRY = range(9)
# Index 0 means unused for each field. Duration uses nearest slots between endpoints.
VOCAB = dict(
    kind=9,
    bar=17,
    position=386,
    track=65,
    channel=17,
    instrument=130,
    pitch=129,
    velocity=128,
    duration=1538,
    attack_delta=22,
    end_delta=22,
    numerator=65,
    denominator=129,
    bpm=1025,
    role=len(ROLES) + 1,
)
FIELDS = tuple(VOCAB)


def time_pair(tick, ppq):
    slot = round(Fraction(tick * GRID, ppq))
    return slot, tick - round(Fraction(slot * ppq, GRID))


def ticks(slot, delta, ppq):
    return round(Fraction(slot * ppq, GRID)) + delta


@dataclass(frozen=True)
class Event:
    bar: int
    track: int
    channel: int
    instrument: int
    position: int
    duration: int
    pitch: int
    velocity: int
    attack_delta: int
    end_delta: int
    release: int
    voice: str

    def decode(self, bars, ppq):
        origin = bars[self.bar]
        return Note(
            origin + ticks(self.position, self.attack_delta, ppq),
            origin + ticks(self.position + self.duration, self.end_delta, ppq),
            self.pitch,
            self.velocity,
            self.channel,
            self.release,
            self.voice,
        )


def encode(project, bars):
    programs = {}
    for t in project.tracks:
        for e in t.events:
            if e["type"] == "program_change":
                programs.setdefault(e["channel"], []).append((e["time"], e["program"]))
    for seq in programs.values():
        seq.sort(key=lambda item: item[0])
    for i, t in enumerate(project.tracks):
        for n in sorted(t.notes):
            bar = bisect_right(bars, n.start) - 1
            start, a = time_pair(n.start - bars[bar], project.ppq)
            end, b = time_pair(n.end - bars[bar], project.ppq)
            changes = programs.get(n.channel, [])
            j = bisect_right(changes, n.start, key=lambda pair: pair[0])
            program = 128 if n.channel == 9 else changes[j - 1][1] if j else 0
            yield Event(
                bar,
                i,
                n.channel,
                program,
                start,
                end - start,
                n.pitch,
                n.velocity,
                a,
                b,
                n.release,
                n.voice,
            )


def row(kind, bar=0, **fields):
    data = dict(kind=kind, bar=bar + 1, **fields)
    for key, val in data.items():
        if not 0 <= val < VOCAB[key]:
            raise ValueError(f"{key}={val} outside training vocabulary")
    return [data.get(k, 0) for k in FIELDS]


def note_row(e, first, ppq):
    def delta(x):
        # Keep non-zero offsets on the correct side of the bar boundary.
        scaled = round(Fraction(480 * x, ppq))
        return 11 + (scaled or (x > 0) - (x < 0))

    return row(
        NOTE,
        e.bar - first,
        position=e.position + 1,
        track=e.track + 1,
        channel=e.channel + 1,
        instrument=e.instrument + 1,
        pitch=e.pitch + 1,
        velocity=e.velocity,
        duration=e.duration + 1,
        attack_delta=delta(e.attack_delta),
        end_delta=delta(e.end_delta),
    )


def controls(project, bars, first, last):
    settings = {
        "set_tempo": {0: dict(tempo=500000)},
        "time_signature": {0: dict(numerator=4, denominator=4)},
    }
    for t in project.tracks:
        for e in t.events:
            if e["type"] in settings:
                settings[e["type"]][e["time"]] = e
    for kind, values in settings.items():
        active = max(k for k in values if k <= bars[first])
        for tick in sorted(values):
            if not active <= tick < bars[last]:
                continue
            e = values[tick]
            at = max(tick, bars[first])
            bar = bisect_right(bars, at) - 1
            pos = time_pair(at - bars[bar], project.ppq)[0] + 1
            if kind == "set_tempo":
                yield row(
                    TEMPO, bar - first, position=pos, bpm=max(1, round(60000000 / e["tempo"]))
                )
            else:
                yield row(
                    METER,
                    bar - first,
                    position=pos,
                    numerator=e["numerator"],
                    denominator=e["denominator"],
                )


def example(project, bars, events, first, last, hidden, rhythm=False):
    """hidden is a set of absolute (bar, track) pairs. No target counts in context."""
    if not 0 <= first < last < len(bars) or last - first > 16 or not hidden:
        raise ValueError("Invalid window or mask")
    context = [row(BAR, b - first) for b in range(first, last)]
    context.extend(controls(project, bars, first, last))
    for b, t in sorted(hidden):
        if not first <= b < last or not 0 <= t < len(project.tracks):
            raise ValueError("Invalid target")
        context.append(
            row(MASK, b - first, track=t + 1, role=ROLES.index(project.tracks[t].role) + 1)
        )
    answer = []
    hints = set()
    for e in events:
        if e.bar < first and e.decode(bars, project.ppq).end > bars[first]:
            # Sustained notes are protected and cannot be reattacked at the boundary.
            from dataclasses import replace

            end = e.decode(bars, project.ppq).end
            dur, delta = time_pair(end - bars[first], project.ppq)
            carry = replace(e, bar=first, position=0, duration=dur, attack_delta=0, end_delta=delta)
            token = note_row(carry, first, project.ppq)
            token[0] = CARRY
            context.append(token)
        if first <= e.bar < last:
            token = note_row(e, first, project.ppq)
            token[FIELDS.index("role")] = ROLES.index(project.tracks[e.track].role) + 1
            if (e.bar, e.track) in hidden:
                answer.append(token)
                if rhythm:
                    hints.add((e.bar - first, e.track + 1, e.position + 1))
            else:
                context.append(token)
    context.extend(row(ONSET, b, track=t, position=p) for b, t, p in hints)

    def key(r):
        return (r[1], r[2], r[0], r[3], r[6], r)

    return sorted(context, key=key), sorted(answer, key=key) + [row(EOS)]


def decode_notes(rows, bars, first, ppq):
    """Decode bounded training rows, ignoring control tokens. Reject invalid notes."""
    result = []
    for raw in rows:
        fields = dict(zip(FIELDS, map(int, raw), strict=True))
        if any(not 0 <= v < VOCAB[k] for k, v in fields.items()):
            raise ValueError("Invalid categorical id")
        if fields["kind"] == EOS:
            break
        if fields["kind"] != NOTE:
            continue
        required = (
            "track",
            "bar",
            "channel",
            "pitch",
            "velocity",
            "duration",
            "position",
            "attack_delta",
            "end_delta",
        )
        if not all(fields[k] for k in required):
            raise ValueError("Missing note attribute")
        bar = first + fields["bar"] - 1
        if not 0 <= bar < len(bars) - 1:
            raise ValueError("Invalid bar")
        start = fields["position"] - 1
        end = start + fields["duration"] - 1

        def absolute(slot, delta):
            return bars[bar] + ticks(slot, round(Fraction((delta - 11) * ppq, 480)), ppq)

        n = Note(
            absolute(start, fields["attack_delta"]),
            absolute(end, fields["end_delta"]),
            fields["pitch"] - 1,
            fields["velocity"],
            fields["channel"] - 1,
        )
        if not bars[bar] <= n.start < bars[bar + 1]:
            raise ValueError("Decoded attack outside selected bar")
        result.append((fields["track"] - 1, n))
    return result
