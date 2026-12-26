"""Lightweight note confidence model and audio-guided bass expression."""

import json
from bisect import bisect_left, bisect_right
from dataclasses import replace
from pathlib import Path

import numpy as np

from bard.core import Project, Track
from bard.transcribe43 import RATE, audio

WEIGHTS = Path(__file__).with_name("confidence45.json")


def features(song):
    notes = sorted(n for t in song.tracks for n in t.notes if n.channel in (0, 1))
    starts = [n.start for n in notes]
    kicks = sorted(
        n.start for t in song.tracks for n in t.notes if n.channel == 9 and n.pitch == 36
    )
    prev = {}
    for n in notes:
        t = n.start
        group = notes[bisect_left(starts, t - 48) : bisect_right(starts, t + 48)]
        last = prev.get(n.pitch, -960)
        prev[n.pitch] = t
        yield (
            n,
            [
                (n.velocity - 80) / 30,
                min(n.end - t, 480) / 240,
                abs(t - round(t / 120) * 120) / 60,
                abs(t - round(t / 80) * 80) / 40,
                (n.pitch - 60) / 36,
                int(n.channel == 1),
                int(bisect_left(kicks, t - 48) < bisect_right(kicks, t + 48)),
                (max(m.velocity for m in group) - n.velocity) / 30,
                int(any(n.pitch - m.pitch in (12, 19, 24) for m in group)),
                min(t - last, 480) / 480,
            ],
        )


def confidence(song):
    data = json.loads(WEIGHTS.read_text())
    pairs = list(features(song))
    if not pairs:
        return {}
    notes, x = zip(*pairs)
    w, b, v, c = map(np.asarray, data)
    logits = np.tanh(np.array(x) @ w.T + b) @ v.T + c
    return dict(zip(notes, (1 / (1 + np.exp(-logits))).ravel().tolist()))


def bends(signal, notes, bpm):
    # Estimate stable glides only on isolated notes. MIDI wheel assumes +/-2 semitones.
    factor = bpm * 8
    events = []
    end = 0
    for i, n in enumerate(notes):
        overlap = n.start < end or (i + 1 < len(notes) and notes[i + 1].start < n.end)
        end = max(end, n.end)
        if overlap or n.pitch > 56:
            continue
        a, b = round(n.start * RATE / factor), round(n.end * RATE / factor)
        freq = 440 * 2 ** ((n.pitch - 69) / 12)
        size = max(2048, round(6 * RATE / freq))
        if b - a < size + 1323:
            continue
        win = np.hanning(size)
        points = []
        for j in range(a, b - size + 1, 441):
            z = signal[j : j + size]
            if len(z) < size or np.max(abs(z)) < 0.035:
                break
            spec = abs(np.fft.rfft(z * win, 16384))
            k = np.argmax(spec[18:200]) + 18
            if spec[k] < 0.2 * spec.max():
                break
            left, m, r = spec[k - 1 : k + 2]
            delta = 0.5 * (left - r) / (left - 2 * m + r - 1e-10)
            step = 12 * np.log2((k + delta) * RATE / 16384 / freq)
            if abs(step) > 1.98:
                break
            points.append((round((j + size // 2) * factor / RATE), float(step)))
        if len(points) < 4:
            continue
        y = np.array([p[1] for p in points])
        if (
            np.ptp(y) < 0.45
            or np.max(abs(np.diff(y))) > 0.55
            or abs(y[-1] - y[0]) < 0.7 * np.abs(np.diff(y)).sum()
        ):
            continue
        for tick, value in [(n.start, y[0]), *points, (n.end, 0)]:
            events.append(
                dict(type="pitchwheel", time=tick, channel=n.channel, pitch=round(value * 4096))
            )
    return events


def split_voice(notes):
    lead = []
    chords = []
    for n in sorted(notes, key=lambda n: (n.start, -n.pitch)):
        if lead and n.start - lead[-1].start <= 48:
            if n.pitch > lead[-1].pitch:
                chords.append(lead.pop())
                lead.append(n)
            else:
                chords.append(n)
        else:
            lead.append(n)
    return lead, sorted(chords)


def refine(song, folder, details):
    scores = confidence(song)
    # HDemucs sometimes puts a distorted sub into "other". Keep low attacks
    # and their upper voices when the classifier has little bass-stem evidence.
    displaced = sum(n.channel == 0 and n.pitch <= 43 for n in scores)
    threshold = 0.09 if displaced > sum(n.channel == 1 for n in scores) else 0.25

    def reject(n):
        return scores[n] < threshold and n.velocity < 85 and n.pitch > 43

    parts = [song.tracks[0]]
    bass = []
    instruments = []
    removed = moved = 0
    for t in song.tracks[1:]:
        if t.role not in ("bass", "lead"):
            parts.append(t)
            continue
        for n in t.notes:
            if reject(n):
                removed += 1
                continue
            low = n.channel == 0 and n.pitch <= 43
            if low:
                moved += 1
            (bass if low or n.channel == 1 else instruments).append(n)
    lead, chords = split_voice(instruments)
    total_bends = 0
    for name, role, ch, program, notes in [
        ("Bass", "bass", 1, 38, bass),
        ("Lead", "lead", 0, 80, lead),
        ("Chords", "pad", 3, 89, chords),
    ]:
        if not notes:
            continue
        cleaned = []
        last = {}
        for n in sorted(notes):
            if n.pitch in last:
                i = last[n.pitch]
                if n.start - cleaned[i].start < 45:
                    continue
                if cleaned[i].end > n.start:
                    cleaned[i] = replace(cleaned[i], end=n.start)
            last[n.pitch] = len(cleaned)
            cleaned.append(replace(n, channel=ch))
        events = [dict(type="program_change", time=0, channel=ch, program=program)]
        if ch == 1 and "bass" not in details["skipped"]:
            wheel = bends(audio(folder / "bass.wav"), cleaned, details["bpm"])
            total_bends = len(wheel)
            events += wheel
        parts.append(Track(name, cleaned, events, parts[0].end, role))
    if len(parts) == 1:
        raise ValueError("После фильтрации не осталось нот")
    details.update(
        removed=removed,
        reassigned=moved,
        bend_events=total_bends,
        confidence=round(float(np.mean([v for n, v in scores.items() if not reject(n)])), 3)
        if len(scores) > removed
        else None,
        notes={t.name: len(t.notes) for t in parts[1:]},
    )
    return Project(song.ppq, parts)
