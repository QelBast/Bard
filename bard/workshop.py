"""MIDI and sample import, and causal completion of an original Studio phrase."""

import argparse
import base64
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .core import Note, Project, Track, read_midi
from .generate import Engine, Sampler
from .tokens import BAR, FIELDS, MASK, METER, NOTE, TEMPO, row

MEASURE = 1920


def midi(path):
    source = read_midi(path)
    events = sorted((e for t in source.tracks for e in t.events), key=lambda e: e["time"])
    tempi = {e["tempo"] for e in events if e["type"] == "set_tempo"}
    if len(tempi) > 1 or any(
        e["type"] == "time_signature" and (e["numerator"], e["denominator"]) != (4, 4)
        for e in events
    ):
        raise ValueError("Для импорта нужен MIDI в размере 4/4 с постоянным темпом.")
    tempo = next(iter(tempi), 500000)
    if not 100000 <= tempo <= 3000000:
        raise ValueError("Поддерживается темп от 20 до 600 BPM.")

    def tick(value):
        return round(value * 480 / source.ppq)

    length = max(tick(t.length()) for t in source.tracks)
    end = max(4, (length + MEASURE - 1) // MEASURE) * MEASURE
    if end > 4096 * MEASURE:
        raise ValueError("Максимальная длина проекта — 4096 тактов.")
    markers = {
        tick(e["time"]): e["text"]
        for e in events
        if e["type"] == "marker" and tick(e["time"]) < end
    }
    conductor = Track(
        "Arrangement",
        events=[
            dict(type="set_tempo", time=0, tempo=tempo),
            dict(type="time_signature", time=0, numerator=4, denominator=4),
            *[dict(type="marker", time=t, text=name) for t, name in markers.items()],
        ],
        end=end,
    )
    tracks = [conductor]
    for track in source.tracks:
        channels = sorted({n.channel for n in track.notes})
        for ch in channels:
            notes = [
                replace(n, start=tick(n.start), end=max(tick(n.start) + 1, tick(n.end)))
                for n in track.notes
                if n.channel == ch
            ]
            if any(n.end > end for n in notes):
                raise ValueError("Нота короче одного тика на границе проекта.")
            program = [
                dict(e, time=tick(e["time"]))
                for e in track.events
                if e.get("channel") == ch
                and e["type"]
                in {"program_change", "control_change", "pitchwheel", "aftertouch", "polytouch"}
            ]
            gm = next((e["program"] for e in program if e["type"] == "program_change"), 0)
            role = "drums" if ch == 9 else "bass" if 32 <= gm <= 39 else "lead"
            name = track.name or f"Партия {len(tracks)}"
            tracks.append(
                Track(
                    name + (f" · {ch + 1}" if len(channels) > 1 else ""), notes, program, end, role
                )
            )
    if len(tracks) == 1:
        raise ValueError("В MIDI нет нот.")
    return Project(480, tracks)


def sample(path):
    sys.path.insert(0, str(Path("runs/audio-libs").resolve()))
    from pedalboard.io import AudioFile

    with AudioFile(str(path)) as audio:
        if not 0 < audio.frames <= audio.samplerate * 30 or audio.num_channels > 2:
            raise ValueError("Выберите моно или стереосемпл длиной до 30 секунд.")
        with audio.resampled_to(44100) as reader:
            data = reader.read(44100 * 30)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("Не удалось прочитать семпл.")
    pcm = (np.clip(data.T, -1, 1) * 32767).astype("<i2")
    return dict(name=path.name, channels=data.shape[0], pcm=base64.b64encode(pcm).decode(), root=60)


def complete(song, index, start, stop, count, seed, network):
    track = song.tracks[index]
    if track.role == "drums":
        raise ValueError("Для продолжения выберите мелодическую партию.")
    phrase = sorted(n for n in track.notes if start <= n.start < stop)
    if not phrase or stop <= start or (stop - start) % MEASURE or count not in (1, 2, 4, 8):
        raise ValueError("Выберите один или несколько тактов с нотами.")
    sampler = Sampler(seed, 0.9, 8, 0.92)
    tempo = next(e["tempo"] for e in song.tracks[0].events if e["type"] == "set_tempo")
    # Infer the diatonic collection from durations, with the phrase ending as tie breaker.
    weights = Counter()
    for n in phrase:
        weights[n.pitch % 12] += min(n.end - n.start, 480)
    scales = [{(root + k) % 12 for k in [0, 2, 4, 5, 7, 9, 11]} for root in range(12)]
    scale = max(scales, key=lambda pcs: sum(weights[p] for p in pcs))
    # Use the last sounding bars when a hand-drawn phrase ends in empty bars.
    phrase_bars = 1 + (phrase[-1].start - start) // MEASURE
    history = phrase[:]
    mid = int(np.median([n.pitch for n in phrase]))
    low, high = max(0, mid - 10), min(127, mid + 10)
    result = []
    previous = phrase[-1].pitch

    def token(note, b, origin):
        return row(
            NOTE,
            b,
            track=2,
            channel=1,
            instrument=41,
            role=1,
            position=min(96, max(1, 1 + round((note.start - origin) / 20))),
            duration=min(1537, 1 + max(1, round((note.end - note.start) / 20))),
            pitch=note.pitch + 1,
            velocity=note.velocity,
            attack_delta=11,
            end_delta=11,
        )

    for bar in range(count):
        origin = stop + bar * MEASURE
        network.reset()
        network.push(row(TEMPO, bpm=round(60000000 / tempo), position=1))
        network.push(row(METER, numerator=4, denominator=4, position=1))
        for b in range(3):
            left = origin - (3 - b) * MEASURE
            network.push(row(BAR, b))
            for n in [n for n in history if left <= n.start < left + MEASURE][-64:]:
                network.push(token(n, b, left))
        network.push(row(BAR, 3))
        network.push(row(MASK, 3, track=2, role=1))
        logits = network.push([0] * len(FIELDS))
        base = start + (bar % phrase_bars) * MEASURE
        rhythm = {n.start - base: n for n in phrase if base <= n.start < base + MEASURE}
        if not rhythm:
            rhythm = {n.start % MEASURE: n for n in phrase[-4:]}
        offsets = sorted(rhythm)[:64]
        for j, pos in enumerate(offsets):
            ref = rhythm[pos]
            tick = origin + pos
            chord = {
                n.pitch % 12
                for t in song.tracks
                if t is not track and t.role != "drums"
                for n in t.notes
                if n.start <= tick + 30 and n.end > tick
            }
            options = [p for p in range(low, high + 1) if p % 12 in scale | chord]
            if len(result) >= 2 and result[-1].pitch == result[-2].pitch:
                options = [p for p in options if p != previous]
            contour = 0 if j == 0 else ref.pitch - rhythm[offsets[j - 1]].pitch
            target = ref.pitch if j == 0 else previous + np.clip(contour, -7, 7)
            prior = [
                -0.17 * abs(p - previous)
                - 0.33 * abs(p - target)
                - 0.95 * (contour * (p - previous) < 0)
                - 1.8 * (p == previous)
                + 1.8 * (p % 12 in chord)
                + 0.9
                * (bar == count - 1 and j == len(offsets) - 1 and p % 12 == phrase[0].pitch % 12)
                for p in options
            ]
            # Bound the learned preference for one register of the training instruments.
            raw = logits["pitch"]
            local = raw[np.array(options) + 1]
            scores = np.clip((raw - local.mean()) / max(1.0, local.std()), -2, 2)
            pitch = sampler.draw(scores, options, prior)
            room = (offsets[j + 1] if j + 1 < len(offsets) else MEASURE) - pos
            length = min(room, ref.end - ref.start)
            n = Note(tick, tick + length, pitch, ref.velocity, ref.channel)
            result.append(n)
            history.append(n)
            previous = pitch
            logits = network.push(token(n, 3, origin))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["midi", "sample", "continue", "transcribe"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("args", type=int, nargs="*")
    args = parser.parse_args()
    if args.action == "transcribe":
        from .transcribe43 import MODES, convert

        mode, bpm, sensitivity = args.args
        convert(args.source, MODES[mode], bpm, sensitivity).save(args.out)
    elif args.action == "midi":
        midi(args.source).save(args.out)
    else:
        payload = (
            sample(args.source)
            if args.action == "sample"
            else [
                asdict(n)
                for n in complete(
                    Project.load(args.source), *args.args, Engine(Path("runs/mixed-v2.int8.onnx"))
                )
            ]
        )
        args.out.write_text(json.dumps(payload), encoding="utf8")
