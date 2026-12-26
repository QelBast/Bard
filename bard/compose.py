"""Generate a four-voice score from a learned beat plan and Bard note logits."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .core import Note
from .generate import PARTS, Engine, Sampler, choose_pitch, quartet
from .planner import SIZES, TRIADS, Planner, unpack
from .tokens import FIELDS, NOTE, encode, example, row


@torch.inference_mode()
def plan(model, sampler, max_bars, temperature, *, prefix=(), full=False):
    previous = list(SIZES)
    state = None
    age = 0
    beats = []
    for i in range(4 * max_bars):
        x = torch.tensor([[previous + [min(age, 47), min(i // 4, 63), i % 4]]])
        heads, state = model(x, state)
        previous = []
        for j, h in enumerate(heads):
            if i < len(prefix) and prefix[i][j] is not None:
                previous.append(prefix[i][j])
                continue
            if j == len(heads) - 1 and age < 3:
                # Only one of 1499 training phrases was shorter than four beats.
                previous.append(0)
                continue
            probs = torch.softmax(h[0, 0].double() / temperature, 0).numpy()
            previous.append(int(sampler.rng.choice(len(probs), p=probs)))
        if full and previous[-1] == 2:
            previous[-1] = 1
        beats.append(previous)
        age = 0 if previous[-1] else age + 1
        if previous[-1] == 2:
            break
    return beats


def attacks(beats):
    """A hold after silence stays silent. Return start, voice and exclusive end."""
    intervals = []
    for v in PARTS:
        active = None
        for b, beat in enumerate(beats):
            for j, cell in enumerate(unpack(beat[v])):
                t = 4 * b + j
                if cell == 2:
                    continue
                if active is not None:
                    intervals.append((active, v, t))
                active = t if cell == 1 else None
        if active is not None:
            intervals.append((active, v, len(beats) * 4))
    return sorted(intervals)


def realize(beats, engine, sampler, bpm, tonic, *, anchors=None, preceding=None):
    bars_count = math.ceil(len(beats) / 4)
    project = quartet(bars_count, bpm)
    bars = project.bars()
    spans = attacks(beats)
    if not spans:
        raise ValueError("Empty sampled plan. Choose another seed.")
    for first in range(0, bars_count, 4):
        last = min(first + 4, bars_count)
        local = [s for s in spans if first * 16 <= s[0] < last * 16]
        if not local:
            continue
        hidden = {(b, i) for b in range(first, last) for i in PARTS}
        context, _ = example(project, bars, encode(project, bars), first, last, hidden)
        engine.reset()
        for event in context:
            engine.push(event)
        scores = engine.push([0] * len(FIELDS))
        for k, (start, i, end) in enumerate(local):
            tick = start * 120
            b = start // 4
            chord = [(p + tonic) % 12 for p in TRIADS[beats[b][0]]]
            others = {
                j: t.notes[-1].pitch
                for j, t in enumerate(project.tracks)
                if j != i and t.notes and t.notes[-1].end > tick
            }
            notes = project.tracks[i].notes
            prev = notes[-1].pitch if notes else (preceding or {}).get(i, sum(PARTS[i][2:]) // 2)
            pitch = (anchors or {}).get((start, i))
            if pitch is None:
                pitch = choose_pitch(
                    scores["pitch"], sampler, i, chord, prev, others, start % 16 == 0
                )
            velocity = 1 + sampler.draw(scores["velocity"], range(57, 100), [0] * 43)
            velocity += 4 * (start % 16 == 0) - 2 * (i - 1) - 5 * (beats[b][-1] != 0)
            notes.append(Note(tick, end * 120, pitch, velocity, i - 1))
            if k + 1 < len(local):
                token = row(
                    NOTE,
                    start // 16 - first,
                    track=i + 1,
                    channel=i,
                    instrument=PARTS[i][1] + 1,
                    pitch=pitch + 1,
                    position=start % 16 * 6 + 1,
                    duration=(end - start) * 6 + 1,
                    velocity=velocity,
                    role=1,
                    attack_delta=11,
                    end_delta=11,
                )
                scores = engine.push(token)
    phrase = 1
    for b, beat in enumerate(beats):
        if b == 0 or beats[b - 1][-1]:
            project.tracks[0].events.append(
                dict(type="marker", time=b * 480, text=f"Phrase {phrase}")
            )
            phrase += 1
    return project


def main():
    p = argparse.ArgumentParser()
    p.add_argument("planner", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-bars", type=int, default=32)
    p.add_argument("--tonic", type=int, choices=range(12), default=2)
    p.add_argument("--bpm", type=int, default=96)
    p.add_argument("--temperature", type=float, default=1)
    a = p.parse_args()
    if not 1 <= a.max_bars <= 64 or a.out.exists():
        p.error("Choose a new directory and between 1 and 64 bars")
    torch.set_num_threads(2)
    net = Planner()
    net.load_state_dict(torch.load(a.planner, map_location="cpu", weights_only=True)["weights"])
    engine = Engine(a.model)
    sampler = Sampler(a.seed, a.temperature, 8, 0.92)
    start = time.perf_counter()
    beats = plan(net.eval(), sampler, a.max_bars, a.temperature)
    project = realize(beats, engine, sampler, a.bpm, a.tonic)
    summary = dict(
        seconds=time.perf_counter() - start,
        beats=len(beats),
        phrase_starts=[i + 1 for i in range(len(beats)) if not i or beats[i - 1][-1]],
        ending="model" if beats[-1][-1] == 2 else "limit",
        distinct_chords=len({b[0] for b in beats}),
        notes=[len(t.notes) for t in project.tracks[1:]],
    )
    print(summary)
    a.out.mkdir(parents=True)
    project.save(a.out / "quartet.bard")
    project.midi(a.out / "quartet.mid")
    (a.out / "plan.json").write_text(
        json.dumps(dict(settings=vars(a), summary=summary, frames=beats), default=str, indent=2)
    )


if __name__ == "__main__":
    main()
