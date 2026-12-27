"""Symbolic project. All timestamps are integer ticks in the source PPQ."""

import json
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import mido


@dataclass(frozen=True, order=True)
class Note:
    start: int
    end: int
    pitch: int
    velocity: int
    channel: int = 0
    release: int = 0
    voice: str = ""

    def __post_init__(self):
        if not (
            0 <= self.start < self.end
            and 0 <= self.pitch < 128
            and 1 <= self.velocity <= 127
            and 0 <= self.channel < 16
            and 0 <= self.release < 128
        ):
            raise ValueError(f"Invalid note: {self}")


@dataclass
class Track:
    name: str
    notes: list[Note] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)  # absolute mido message dictionaries
    end: int = 0
    role: str = "unknown"

    def length(self):
        return max(
            self.end,
            max((n.end for n in self.notes), default=0),
            max((e["time"] for e in self.events), default=0),
        )


@dataclass
class Project:
    ppq: int
    tracks: list[Track]
    pickup: int = 0

    def __post_init__(self):
        if not 0 < self.ppq <= 32767 or not self.tracks or self.pickup < 0:
            raise ValueError("Invalid PPQ, pickup or empty project")

    def save(self, path, *, hook_composer=None):
        data = {"version": 1, **asdict(self)}
        if hook_composer:
            data["hook_composer"] = hook_composer
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if data.pop("version") != 1:
            raise ValueError("Unknown project version")
        data.pop("pinned", None)
        data.pop("hook_composer", None)  # Studio-only generation report
        data.pop("realism55", None)
        data.pop("studio_mix", None)  # Studio-only controls, never load plugins here
        for t in data["tracks"]:
            t.pop("cuts", None)
            t.pop("curves", None)
            t["notes"] = [Note(**n) for n in t["notes"]]
        data["tracks"] = [Track(**t) for t in data["tracks"]]
        return cls(**data)

    def bars(self):
        """Start ticks and exclusive final boundary. Meter changes start a new bar."""
        meters = {0: (4, 4)}
        for track in self.tracks:
            for event in track.events:
                if event["type"] == "time_signature":
                    meters[event["time"]] = (event["numerator"], event["denominator"])
        end = max(t.length() for t in self.tracks)
        out = [0]
        for start, stop in zip(sorted(meters), sorted(meters)[1:] + [end]):
            num, den = meters[start]
            step = Fraction(4 * self.ppq * num, den)
            if step < 1:
                raise ValueError("Meter below tick resolution")
            pos = Fraction(start)
            while pos < stop:
                pos += self.pickup if pos == 0 and self.pickup else step
                boundary = min(stop, round(pos)) if stop < end else round(pos)
                out.append(boundary)
        return out

    def midi(self, path):
        mid = mido.MidiFile(type=1, ticks_per_beat=self.ppq, charset="utf8")
        for t in self.tracks:
            dst = mid.add_track()
            events = [(0, -2, mido.MetaMessage("track_name", name=t.name))]
            for e in t.events:
                cls = mido.Message if e["type"] in mido.messages.SPEC_BY_TYPE else mido.MetaMessage
                events.append((e["time"], 0, cls.from_dict(e)))
            for n in t.notes:
                events.append(
                    (
                        n.start,
                        1,
                        mido.Message(
                            "note_on", channel=n.channel, note=n.pitch, velocity=n.velocity
                        ),
                    )
                )
                events.append(
                    (
                        n.end,
                        -1,
                        mido.Message(
                            "note_off", channel=n.channel, note=n.pitch, velocity=n.release
                        ),
                    )
                )
            last = 0
            for tick, _, msg in sorted(events, key=lambda x: x[:2]):
                dst.append(msg.copy(time=tick - last))
                last = tick
            dst.append(mido.MetaMessage("end_of_track", time=t.length() - last))
        mid.save(str(path))


def read_midi(path):
    try:
        mid = mido.MidiFile(str(path), charset="utf8")
    except UnicodeDecodeError:
        mid = mido.MidiFile(str(path), charset="latin1")
    if mid.type == 2:
        raise ValueError("Independent MIDI type 2 sequences unsupported")
    tracks = []
    for src in mid.tracks:
        t = Track(src.name)
        active = defaultdict(deque)
        for msg in src:
            t.end += msg.time
            if msg.type == "note_on" and msg.velocity:
                active[msg.channel, msg.note].append((t.end, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                queue = active[msg.channel, msg.note]
                if not queue:
                    raise ValueError("Unmatched MIDI note-off")
                start, v = queue.popleft()
                t.notes.append(Note(start, t.end, msg.note, v, msg.channel, msg.velocity))
            elif msg.type not in ("track_name", "end_of_track"):
                if msg.type == "unknown_meta":
                    raise ValueError("Unknown MIDI meta event")
                t.events.append(dict(msg.dict(), time=t.end))
        if any(active.values()):
            raise ValueError("Unclosed MIDI note")
        t.notes.sort()
        tracks.append(t)
    if mid.type == 0 and len({n.channel for n in tracks[0].notes}) > 1:
        source = tracks[0]
        channels = sorted({n.channel for n in source.notes})
        tracks = [
            Track(
                "Conductor",
                events=[e for e in source.events if e.get("channel") not in channels],
                end=source.end,
            )
        ]
        for ch in channels:
            tracks.append(
                Track(
                    f"{source.name or 'Track'} Ch {ch + 1}",
                    [n for n in source.notes if n.channel == ch],
                    [e for e in source.events if e.get("channel") == ch],
                    source.end,
                )
            )
    return Project(mid.ticks_per_beat, tracks)


def read(path):
    path = Path(path)
    if path.suffix.lower() in {".mid", ".midi"}:
        return read_midi(path)
    if path.suffix.lower() in {".xml", ".musicxml", ".mxl"}:
        from .score import read_score

        return read_score(path)
    if path.suffix.lower() == ".bard":
        return Project.load(path)
    raise ValueError(f"Unsupported format: {path.suffix}")
