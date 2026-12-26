"""Long-form composition with explicit motif memory, independent of the KV window."""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from .compose import attacks, plan, realize
from .form import FormNet, lag_class
from .generate import PARTS, Engine, Sampler, quartet
from .planner import Planner, unpack

BAR = 1920
HIT = 1 + 2 * 3 + 2 * 9 + 2 * 27
HOLD = 80


@torch.inference_mode()
def arrange(net, bars, rng):
    if not 32 <= bars <= 320:
        raise ValueError("Choose a duration of 32–320 bars")
    # Reserve a four-bar opening and a closing cadence. The middle uses 4–8 bar phrases.
    middle = bars - 8
    count = math.ceil(middle / 8)
    lengths = [8] * count
    for j in range(8 * count - middle):
        lengths[count - 1 - j % count] -= 1
    sections = []
    previous = [4, 3]
    state = None
    offset = 0
    memory = {}
    for j, size in enumerate([4, *lengths, 4]):
        progress = offset / bars
        energy = 0 if j in (0, count + 1) else 2 if j == count or 0.54 <= progress < 0.73 else 1
        (recall, _), state = net(torch.tensor([[previous]]), torch.tensor([[progress]]), state)
        probs = recall[0, 0].softmax(0).tolist()
        ref = None
        if j == 0:
            label = "Prelude"
        elif j == count + 1:
            label = "Coda"
        elif j in (1, 2):
            label = "AB"[j - 1]
        elif j == count:
            label = "A"
        elif j == count - 1 and j >= 4:
            label = "B" if sections[-1]["theme"] != "B" else "Bridge"
        else:
            options = ["Bridge"] if sections[-1]["theme"] != "Bridge" else []
            options.extend(
                t
                for t in memory
                if sections[-1]["theme"] != t and not (j == count - 1 and t == "A")
            )
            weights = []
            for t in options:
                if t == "Bridge":
                    weights.append(probs[0] * 0.24)
                else:
                    distance = offset - memory[t]
                    weights.append(probs[lag_class(round(distance / 4))] * (1 + distance / 16))
            if not options:
                label = "Bridge"
            else:
                label = str(rng.choice(options, p=[w / sum(weights) for w in weights]))
        ref = memory.get(label)
        mode = "new"
        if ref is not None:
            modes = ["echo", "sequence", "answer"]
            used = {s["mode"] for s in sections}
            fresh = [m for m in modes if m not in used]
            choices = fresh or [m for m in modes if m != sections[-1]["mode"]]
            mode = "reprise" if j == count else str(rng.choice(choices))

        if label in ("A", "B"):
            memory[label] = offset
        sections.append(
            dict(
                theme=label,
                mode=mode,
                first_bar=offset + 1,
                bars=size,
                energy=energy,
                source_bar=None if ref is None else ref + 1,
                recall_probabilities=probs,
            )
        )
        previous = [0 if ref is None else lag_class(round((offset - ref) / 4)), energy]
        # Step through the second four-bar block without making another section decision.
        if size > 4:
            _, state = net(torch.tensor([[previous]]), torch.tensor([[(offset + 4) / bars]]), state)
            previous = [0, energy]
        offset += size
    return sections


def motif_prefix(memory, mode):
    """Keep the lead rhythm and aligned harmony. Regenerate inner voices on each visit."""
    if memory is None:
        return [], {}
    lead = 3 if mode == "echo" else 1
    shift = -12 if mode == "echo" else 0
    if mode == "sequence":
        shift = 2 if max(p for _, p in memory["notes"]) <= 82 else -2
    anchors = {}
    prefix = []
    for beat in memory["frames"]:
        chord = beat[0]
        new_root = (chord % 12 + shift) % 12
        f = [chord // 12 * 12 + new_root, None, None, None, None, beat[-1]]
        f[lead] = beat[1]
        prefix.append(f)
    if mode == "answer":
        # Develop just the first bar, stretching the motif to double its length.
        prefix = []
        for beat in memory["frames"][:4]:
            cells = [cell for v in unpack(beat[1]) for cell in (v, 2 if v else 0)]
            for start in (0, 4):
                f = [beat[0], None, None, None, None, 0]
                f[lead] = sum(c * 3**i for i, c in enumerate(cells[start : start + 4]))
                prefix.append(f)
    for tick, pitch in memory["notes"]:
        if mode == "answer":
            if tick >= 16:
                continue
            tick *= 2
        # Preserve the entire contour, including high viola notes (up to C5).
        # Both shifted ranges lie within the playable ranges of these instruments.
        anchors[tick, lead] = pitch + shift
    return prefix, anchors


def candidates(net, sampler, section, prefix):
    # Select a phrase with the requested activity, retaining neural beat predictions.
    bars = section["bars"]
    target = [10, 16, 23][section["energy"]]
    best = None
    for _ in range(5):
        frames = plan(net, sampler, bars, sampler.temperature, prefix=prefix, full=True)
        spans = attacks(frames)
        lead = [s for s in spans if s[1] == 1 and s[0] < 32]
        score = abs(len(spans) / bars - target) + max(0, 5 - len(lead)) * 5
        if best is None or score < best[0]:
            best = score, frames
    return best[1]


def shape(frames, section):
    label = section["theme"]
    # Force a clean hand-off at the end of the borrowed two-bar fragment.
    if section["mode"] != "new":
        lead = 3 if section["mode"] == "echo" else 1
        if frames[8][lead] % 3 == 2:
            frames[8][lead] -= 1
    if label == "Prelude":
        for b, f in enumerate(frames):
            if b < 8:
                f[2] = 0
            if b < 4:
                f[1] = 0
    if label == "Bridge":
        for f in frames[:8]:
            f[1] = 0
    if label == "Coda":
        frames[-6:] = [
            [7, HIT, HIT, HIT, HIT, 0],
            [7, HOLD, HOLD, HOLD, HOLD, 0],
            [0, HIT, HIT, HIT, HIT, 0],
        ] + [[0, HOLD, HOLD, HOLD, HOLD, 0] for _ in range(3)]
        frames[-1][-1] = 2
    else:
        frames[-1][-1] = 1


def compose(net, form, engine, sampler, bars, bpm, tonic):
    sections = arrange(form, bars, sampler.rng)
    result = quartet(1, bpm)
    for track in result.tracks:
        track.end = bars * BAR
    themes = {}
    previous = {}
    for s in sections:
        label = s["theme"]
        offset = (s["first_bar"] - 1) * BAR
        if s["mode"] == "answer" and not any(t < 16 for t, _ in themes[label]["notes"]):
            s["mode"] = "sequence"
        prefix, anchors = motif_prefix(themes.get(label), s["mode"])
        frames = candidates(net, sampler, s, prefix)
        shape(frames, s)
        if label == "Coda":
            # End with tonic in the outer voices and a complete major triad.
            for i, degree in enumerate([0, 7, 4, 0], 1):
                _, _, lo, hi = PARTS[i]
                options = [n for n in range(lo, hi + 1) if n % 12 == (tonic + degree) % 12]
                anchors[(len(frames) - 4) * 4, i] = min(
                    options, key=lambda n: abs(n - (lo + hi) / 2)
                )
        piece = realize(frames, engine, sampler, bpm, tonic, anchors=anchors, preceding=previous)
        if label in ("A", "B") and label not in themes:
            notes = [(n.start // 120, n.pitch) for n in piece.tracks[1].notes if n.start < 2 * BAR]
            if not notes:
                raise ValueError("Empty theme. Change seed.")
            themes[label] = dict(first_bar=s["first_bar"], notes=notes, frames=frames[:8])
        if prefix:
            s["motif_origin"] = themes[label]["first_bar"]
            s["anchors"] = len(anchors)
            if not all(
                any(n.start == t * 120 and n.pitch == p for n in piece.tracks[i].notes)
                for (t, i), p in anchors.items()
            ):
                raise ValueError("Motif lost during decoding")
        s["frames"] = frames
        s["note_count"] = sum(len(t.notes) for t in piece.tracks)
        title = f"{label} ({s['mode']})" if prefix else label
        result.tracks[0].events.append(dict(type="marker", time=offset, text=title))
        for i in PARTS:
            track = result.tracks[i]
            for n in piece.tracks[i].notes:
                progress = n.start / (s["bars"] * BAR)
                dynamic = (-11, 0, 8)[s["energy"]] + round(5 * math.sin(math.pi * progress))
                if label == "Coda":
                    dynamic -= int(progress * 9)
                track.notes.append(
                    replace(
                        n,
                        start=n.start + offset,
                        end=n.end + offset,
                        velocity=max(1, min(127, n.velocity + dynamic)),
                    )
                )
            if track.notes:
                previous[i] = track.notes[-1].pitch
    return result, dict(sections=sections, themes=themes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("form", type=Path)
    p.add_argument("planner", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--minutes", type=float, default=3)
    p.add_argument("--bpm", type=int, default=96)
    p.add_argument("--tonic", type=int, choices=range(12), default=2)
    p.add_argument("--temperature", type=float, default=1)
    a = p.parse_args()
    if a.out.exists() or not 30 <= a.bpm <= 240:
        p.error("Choose new output directory and 30–240 BPM")
    bars = round(a.minutes * a.bpm / 4)
    torch.set_num_threads(2)
    net = Planner()
    form = FormNet()
    for model, path in ((net, a.planner), (form, a.form)):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
        model.eval()
    sampler = Sampler(a.seed, a.temperature, 8, 0.92)
    engine = Engine(a.model)
    start = time.perf_counter()
    project, report = compose(net, form, engine, sampler, bars, a.bpm, a.tonic)
    report.update(
        settings=vars(a),
        bars=bars,
        seconds=bars * 240 / a.bpm,
        compute_seconds=time.perf_counter() - start,
    )
    a.out.mkdir(parents=True)
    project.save(a.out / "quartet.bard")
    project.midi(a.out / "quartet.mid")
    (a.out / "form.json").write_text(json.dumps(report, default=str, indent=2))
    print(
        report["compute_seconds"],
        [(s["first_bar"], s["theme"], s["mode"]) for s in report["sections"]],
    )


if __name__ == "__main__":
    main()
