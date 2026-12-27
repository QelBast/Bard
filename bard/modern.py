"""Arrange an original electronic track from a beat planner, a groove model and Bard pitch logits."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import genres
from .arrangement import SCHEMA, Arrangement
from .compose import plan
from .composer import GENRES, VERSION
from .core import Note, Project, Track
from .critic import select
from .form_decoder import decode
from .generate import Engine, Sampler
from .groove import LANES, SECTIONS, STYLES, Groove, rhythm
from .motif import SCHEMA as MOTIF_SCHEMA
from .motif import MotifNet
from .perform import options, render
from .phrases import develop, pitches, voice_lead
from .planner import TRIADS, Planner
from .polyphony import EXTRA, Ensemble
from .response import answer, reference
from .sections import SectionNet
from .tokens import BAR as BAR_TOKEN
from .tokens import FIELDS, MASK, METER, NOTE, TEMPO, row
from .tonality import SCALES, palette, passing

# name, channel (zero based), GM program, role
PARTS = [(name, 9, None, "drums") for name in LANES[:4]] + [
    ("Synth Bass", 0, 38, "bass"),
    ("Arpeggio", 1, 81, "arp"),
    ("Synth Stabs", 2, 62, "chords"),
    ("Lead", 3, 80, "lead"),
    ("Atmosphere", 4, 89, "pad"),
]
BAR = 1920
STEP = 120


def structure(rng, blocks, section_net=None, genre_stats=None):
    if not 16 <= blocks <= 64:
        raise ValueError("Use 64–256 bars, in multiples of four")
    if genre_stats and genre_stats.get("profile") in genres.PROFILES:
        order, lengths = genres.form(rng, blocks, genre_stats["profile"])
    elif section_net is not None:
        order, lengths = decode(section_net, rng, blocks, genre_stats)
    else:
        order, lengths = legacy_form(rng, blocks)
    result = []
    for name, n in zip(order, lengths):
        result.append(dict(name=name, first_bar=1 + sum(s["bars"] for s in result), bars=4 * n))
    return result


def legacy_form(rng, blocks):
    # A constrained form with two tension / release cycles and a variable middle.
    order = [
        "Intro",
        "Verse",
        "Chorus",
        "Build",
        "Drop",
        "Breakdown",
        "Verse",
        "Chorus",
        "Build",
        "Drop",
        "Outro",
    ]
    if rng.random() < 0.5:
        order.insert(7, "Build")
        order.pop(9)
    if blocks >= 26 and rng.random() < 0.65:
        order[-1:-1] = ["Breakdown", "Chorus"]
    lengths = [1] * len(order)
    for i in (1, 2, 4, order.index("Drop", 5), order.index("Chorus", 4)):
        lengths[i] += 1
    weights = {
        "Intro": 1,
        "Verse": 4,
        "Chorus": 3,
        "Build": 1,
        "Drop": 5,
        "Breakdown": 2,
        "Outro": 1,
    }
    while sum(lengths) < blocks:
        w = [weights[s] / n**2 for s, n in zip(order, lengths)]
        lengths[int(rng.choice(len(order), p=[v / sum(w) for v in w]))] += 1
    return order, lengths


def harmony(net, sampler, tonic, scale_mode=None, personal=None, degrees=None, transitions=None):
    # Compress four beats into one harmony, choosing scale-compatible candidates.
    frames = plan(net, sampler, 8, sampler.temperature, full=True)
    options = (12, 3, 17, 19, 8, 10, 7)  # i, III, iv, v, VI, VII, V
    if scale_mode:
        options = palette(scale_mode)
    home = 0 if 0 in options else 12
    result = []
    for i in range(8):
        scores = [0.0] * 37
        for c in options:
            overlap = sum(
                len(set(TRIADS[c]) & set(TRIADS[f[0]])) for f in frames[4 * i : 4 * i + 4]
            )
            scores[c + 1] = overlap * 0.55
            if degrees is not None and c < 24:
                scores[c + 1] += 4.0 * degrees[c] ** 0.5
            if transitions is not None and result and c < 24 and result[-1] < 24:
                scores[c + 1] += 2.8 * transitions[result[-1]][c] ** 0.5
            if result and personal:
                scores[c + 1] += personal.chord(result[-1], c)
        allowed = [c for c in options if not result or c != result[-1]]
        result.append(
            home
            if i == 0
            else sampler.draw(torch.tensor(scores).numpy(), allowed, [0] * len(allowed))
        )
    return [[(tonic + pc) % 12 for pc in TRIADS[c]] for c in result]


def hook(engine, sampler, chords, pattern, bpm, personal=None, preferences=None):
    engine.reset()
    engine.push(row(TEMPO, bpm=bpm, position=1))
    engine.push(row(METER, numerator=4, denominator=4, position=1))
    for b in range(4):
        engine.push(row(BAR_TOKEN, b))
        engine.push(row(MASK, b, track=2, role=1))
    logits = engine.push([0] * len(FIELDS))
    prev = 72
    melody = []
    for b, chord in enumerate(chords[:4]):
        onsets = [i for i in range(16) if pattern[16 * b + i][7]]
        if not onsets:
            onsets = [0]
        for i, pos in enumerate(onsets):
            end = onsets[i + 1] if i + 1 < len(onsets) else 16
            length = min(end - pos, 4)
            choices = pitches(chord, 65, 83)
            pitch = sampler.draw(
                logits["pitch"],
                choices,
                [
                    -0.19 * abs(p - prev)
                    - 1.7 * (p == prev)
                    + (
                        0.22 * preferences[1] * min(8, abs(p - prev))
                        if preferences and melody
                        else 0
                    )
                    + (personal.interval(p - prev) if personal and melody else 0)
                    for p in choices
                ],
            )
            melody.append((16 * b + pos, pitch, length))
            prev = pitch
            logits = engine.push(
                row(
                    NOTE,
                    b,
                    track=2,
                    channel=1,
                    instrument=41,
                    role=1,
                    position=pos * 6 + 1,
                    duration=length * 6 + 1,
                    pitch=pitch + 1,
                    velocity=80,
                    attack_delta=11,
                    end_delta=11,
                )
            )
    return melody


def add(t, start, duration, pitch, velocity):
    channel = 9 if t.role == "drums" else t.events[0]["channel"]
    t.notes.append(Note(start, start + duration, pitch, int(max(1, min(127, velocity))), channel))


def accent_bias(profile):
    bands = torch.tensor(profile["bands"], dtype=torch.float32)
    if (
        bands.shape != (3, 16)
        or not torch.isfinite(bands).all()
        or (bands < 0).any()
        or (bands > 1).any()
    ):
        raise ValueError("Expected three normalized bands of sixteen accents")
    # Relative log-odds only. Mixed audio cannot identify individual instruments.
    low, mid, high = bands - bands.mean(1, keepdim=True)
    return (
        torch.stack(
            [low, mid, high, high * 0.6, low * 0.8, high * 0.5, mid * 0.5, mid * 0.5], dim=1
        )
        * 2
    )


def build(
    planner,
    groove,
    engine,
    style,
    bars,
    bpm,
    tonic,
    seed,
    section_net=None,
    arranger=None,
    profile=None,
    scale_mode=None,
    motif=None,
    ensemble=None,
    context=None,
    personal=None,
    planned=None,
    composer=None,
    memory_strength=0,
    hook_count=0,
    relay=True,
    learner=None,
    manual=None,
    pins=None,
    degrees=None,
    transitions=None,
):
    if bars % 4 or not 40 <= bpm <= 220 or not 0 <= tonic < 12:
        raise ValueError("Invalid bars, tempo or tonic")
    bias = accent_bias(profile) if profile is not None else None
    if ensemble:
        bias = ensemble.bias if bias is None else bias + ensemble.bias
    if personal:
        style_bias = torch.tensor(personal.groove)
        bias = style_bias if bias is None else bias + style_bias
    expr = personal.expression if personal else None
    if expr:
        from random import Random

        style_rng = Random(seed + 809)
    sampler = Sampler(seed, 1.0, 8, 0.92)
    rng = sampler.rng
    form_source = "SectionNet" if section_net is not None else "legacy"
    if ensemble and ensemble.stats.get("profile"):
        form_source = "planned" if planned else "Multi-Genre Core"
        if context or pins:
            form_source = "context" if context else "pinned"
    sections = planned or structure(
        rng, bars // 4, section_net, ensemble.stats if ensemble else None
    )
    if pins:
        sections = [dict(s) for s in pins.sections]
    if context:
        sections, guide = context
        sections = [dict(section) for section in sections]
    conductor = Track(
        "Arrangement",
        events=[
            dict(type="set_tempo", time=0, tempo=round(60000000 / bpm)),
            dict(type="time_signature", time=0, numerator=4, denominator=4),
        ],
        end=bars * BAR,
    )
    parts = [
        Track(
            n,
            events=[]
            if pg is None
            else [dict(type="program_change", time=0, channel=ch, program=pg)],
            end=bars * BAR,
            role=role,
        )
        for n, ch, pg, role in PARTS + (EXTRA if ensemble else [])
    ]
    kick, snare, hats, perc, bass, arp, stabs, lead, pad = parts[:9]
    profile_key = ensemble.stats.get("profile") if ensemble else None
    rhythm_rng = np.random.default_rng(seed) if profile_key else None
    calls = {}
    chordsets = {
        k: harmony(planner, sampler, tonic, scale_mode, personal, degrees, transitions)[:4]
        for k in ("Verse", "Chorus", "Drop", "Breakdown")
    }

    def controls(section):
        if composer and composer.active:
            values = composer.section(section)
            if any(values):
                return values
        return None

    def groove_pattern(section):
        return rhythm(groove, style, section, rng, bias=bias, preferences=controls(section))

    if manual:
        from .hook_learning import harmonize

        harmonize(chordsets, manual, tonic, scale_mode)
    themes = {}
    for kind in ("Verse", "Chorus", "Drop"):
        themes[kind] = hook(
            engine,
            sampler,
            chordsets[kind],
            groove_pattern(kind),
            bpm,
            personal,
            controls(kind),
        )
    shape = rng.choice(
        [[0, 1, 2, 3, 2, 1, 2, 1], [0, 2, 1, 3, 0, 2, 3, 1], [0, 1, 3, 2, 1, 2, 0, 1]]
    )
    chart = []
    for section in sections:
        name = section["name"]
        key = name if name in chordsets else "Chorus" if name == "Build" else "Verse"
        section["harmony"] = key
        chart.extend(chordsets[key] * (section["bars"] // 4))
        if name == "Build":
            chart[-1] = [(tonic + i) % 12 for i in TRIADS[7]]
    chart[-1] = chordsets["Verse"][0]
    if context:
        for i, chord in enumerate(guide):
            if chord:
                chart[i] = chord.copy()
    if pins:
        for i, chord in enumerate(pins.guide):
            if chord:
                chart[i] = chord.copy()
            elif pins.bass:
                root = next((n.pitch % 12 for n in pins.bass.notes if n.start // BAR == i), None)
                if root is not None and root not in chart[i]:
                    chart[i] = min(
                        ([(tonic + p) % 12 for p in TRIADS[k]] for k in palette(scale_mode)),
                        key=lambda triad: (root not in triad, -len(set(triad) & set(chart[i]))),
                    )
    voicings = voice_lead(chart)
    if scale_mode:
        scale = {(tonic + pc) % 12 for pc in SCALES[scale_mode]}
        for section in sections:
            if section["name"] == "Build":
                chart[section["first_bar"] + section["bars"] - 2].append((tonic + 5) % 12)
    last_root = 41
    from .hook_composer import HookComposer
    from .musical_memory import MusicalMemory

    picker = (
        HookComposer(seed, hook_count, relay, learner, manual)
        if ensemble and (hook_count or manual) and not context
        else None
    )
    bank = (
        MusicalMemory(memory_strength or 70, motif)
        if ensemble and (memory_strength or manual)
        else None
    )
    last_phrase = max(
        (s["first_bar"] + s["bars"] - 4 for s in sections if s["name"] in themes), default=0
    )
    memories = {}
    visited = set()
    for section_index, section in enumerate(sections):
        name = section["name"]
        returning = name in visited
        visited.add(name)
        origin = section["first_bar"] - 1
        count = section["bars"]
        conductor.events.append(dict(type="marker", time=origin * BAR, text=name))
        chords = chordsets[section["harmony"]]
        section["phrases"] = []
        section["attacks_before"] = [len(t.notes) for t in parts]
        base = groove_pattern(name)
        for b in range(count):
            index = origin + b
            start = index * BAR
            chord = chart[index]
            if b % 4 == 0:
                if context or pins:
                    chords = chart[index : index + 4]
                pattern = base if b == 0 else groove_pattern(name)
                pattern = base[:32] + pattern[32:]
                if name in themes:
                    if arranger is not None:
                        call = [n for n in themes[name] if name != "Verse" or n[0] // 16 != 1]
                        if name not in memories:
                            memories[name] = (index + 1, pattern, reference(pattern, call))
                            phrase, mode = call, "statement"
                        else:
                            _, original, memory = memories[name]
                            pattern, phrase = answer(
                                arranger,
                                rng,
                                original[:32] + pattern[32:],
                                call,
                                memory,
                                chords,
                                name == "Drop",
                                motif,
                                controls(name),
                            )
                            mode = "neural_response"
                    else:
                        phrase, mode = develop(themes[name], chords, b // 4 + 2 * int(returning))
                    section["phrases"].append(dict(first_bar=index + 1, mode=mode))
                    if name in memories:
                        section["phrases"][-1]["source_bar"] = memories[name][0]
                    if ensemble:
                        plan = (
                            bank.retrieve(name, index + 1, b, chords, index + 1 == last_phrase)
                            if bank
                            else None
                        )
                        exchange = (
                            picker.response(name, index + 1, chords, returning)
                            if picker and b == 0
                            else None
                        )

                        decode = partial(
                            ensemble.phrase,
                            guide=phrase,
                            chords=chords,
                            scale=scale if scale_mode else None,
                            section=name,
                            theme=calls.get(name),
                            personal=personal,
                            preferences=controls(name),
                            plan=plan,
                            relay=exchange,
                        )
                        if pins and pins.lead:
                            line = [
                                (min(63, round((n.start - start) / STEP)), max(2, n.pitch), 1)
                                for n in pins.lead.notes
                                if start <= n.start < start + 4 * BAR
                            ]
                            trio, call_memory = decode(rng, guide=line, lock_lead=True)
                        elif picker and picker.report is None:
                            trio, call_memory = picker.choose(rng, decode, index + 1)
                        else:
                            trio, call_memory = decode(rng)
                        if bank:
                            bank.remember(name, index + 1, call_memory, plan)
                        calls.setdefault(name, call_memory)
                        phrase = trio[0]
                        section["phrases"][-1]["polyphony"] = True
                    elif scale_mode:
                        phrase = passing(phrase, scale)
            hits = pattern[b % 4 * 16 : b % 4 * 16 + 16]
            if manual and name in themes:
                hits = [list(hit) for hit in hits]
                for pos, _, _ in manual:
                    if pos // 16 == b % 4:
                        slot = pos % 16
                        if slot % 4 == 0:
                            hits[slot][4] = True
                            hits[slot][0] = True
                        else:
                            hits[slot][2] = True
                            hits[slot][5] = False
            if pins and pins.kick:
                hits = [list(hit) for hit in hits]
                accents = {
                    min(15, round((n.start - start) / STEP))
                    for n in pins.kick.notes
                    if start <= n.start < start + BAR
                }
                for j, hit in enumerate(hits):
                    hit[0] = j in accents
                    if j in accents and j % 4 == 0:
                        hit[4] = True
            if expr:
                hits = expr.arrange(hits, index, bars, style_rng)
            kick_enabled = (
                name not in ("Breakdown",)
                and not (name == "Intro" and b < 2)
                and not (name == "Outro" and count - b <= 2)
            )
            quiet = name in ("Breakdown", "Intro", "Outro")
            drop = name == "Drop"
            cutoff = 12 if name == "Build" and b == count - 1 else 16
            root = min(
                pitches(chord[:1], 32, 51), key=lambda n: abs(n - last_root) + 0.15 * abs(n - 41)
            )
            if name in themes:
                last_root = root
            voices = voicings[index]
            arp_notes = (*voices, voices[0] + 12)
            if not drop or b % 2 == 0:
                for p in voices[:3]:
                    add(pad, start, BAR - 32, p, 48 if drop else 61)
            if name == "Build" and b == count - 1:
                pad.notes[-3:] = [
                    Note(n.start, start + cutoff * STEP - 30, n.pitch, n.velocity, n.channel)
                    for n in pad.notes[-3:]
                ]
            if len(chord) == 4:
                seventh = min(pitches(chord[3:], 56, 75), key=lambda p: abs(p - 67))
                add(pad, start, cutoff * STEP - 30, seventh, 58)
            if profile_key:
                cfg = ensemble.stats
                lanes, gate = genres.rhythm(
                    profile_key,
                    name,
                    b,
                    count,
                    returning,
                    rhythm_rng,
                    cfg.get("weights"),
                    cfg.get("strength", 75),
                    cfg.get("player42"),
                    sections[section_index + 1]["name"]
                    if section_index + 1 < len(sections)
                    else None,
                )
                for lane, track, pitch, vel in zip(
                    lanes[:4], parts[:4], [36, 38, 42, 45], [116, 106, 78, 86]
                ):
                    if track is kick and not kick_enabled:
                        continue
                    player = cfg.get("player42")
                    kit = player.kit if player else None
                    for pos in sorted(lane):
                        note_pitch = pitch
                        if kit is not None:
                            if track is snare and pos == 24 and 39 in kit:
                                note_pitch = 39
                            if track is snare and pos != 24 and 40 in kit:
                                note_pitch = 40
                            if track is perc:
                                note_pitch = 37 if 37 in kit else 46 if 46 in kit else 45
                            if track is hats and 46 in kit and pos % 24 == 18:
                                note_pitch = 46
                        if pos < cutoff * 3:
                            add(
                                track,
                                start + pos * genres.TICK,
                                min(
                                    76,
                                    (min((i for i in lane if i > pos), default=cutoff * 3) - pos)
                                    * genres.TICK
                                    - 1,
                                ),
                                note_pitch,
                                (vel - 24 if pos % 3 else vel - 13 if pos % 12 else vel + 6)
                                if genres.CATALOG[profile_key]["family"] == "trap" and track is hats
                                else vel
                                if pos % 12 == 0
                                else vel - 9,
                            )
                if pins and pins.kick and lanes[4]:
                    lanes[4].update(
                        min(47, round((n.start - start) / 40))
                        for n in pins.kick.notes
                        if start <= n.start < start + BAR
                    )
                for offset, duration, pitch, vel in genres.bass_line(
                    profile_key, lanes[4], root, gate, b, returning, cfg.get("gate", 100)
                ):
                    add(bass, start + offset, duration, pitch, vel if drop else vel - 12)
                    if profile_key == "melodic-dubstep" and drop:
                        for p in voices[:3]:
                            add(stabs, start + offset, min(duration, 440), p, 82)
            for j, hit in enumerate(hits[:cutoff]):
                tick = start + j * STEP
                pulse = 1 if j % 4 == 0 else 0
                if not profile_key:
                    if kick_enabled and (hit[0] or (drop and j == 0)):
                        add(kick, tick, 90, 36, 112 + 8 * pulse)
                    if hit[1] and name != "Breakdown":
                        add(
                            snare,
                            tick,
                            76,
                            38 if name == "Build" or style == "breaks" else 39,
                            60 + int(52 * b / count) if name == "Build" else 103,
                        )
                    if hit[2]:
                        add(
                            hats,
                            tick,
                            75,
                            46 if j % 4 == 2 and not quiet else 42,
                            68 + int(rng.integers(0, 18)),
                        )
                    if hit[3] and not quiet:
                        add(perc, tick, 80, 45 if j % 2 else 50, 72 + int(rng.integers(0, 17)))
                    if name in ("Verse", "Drop", "Chorus") and (
                        hit[4] or (j == 2 and not any(h[4] for h in hits))
                    ):
                        gap = next((k - j for k in range(j + 1, 16) if hits[k][4]), 16 - j)
                        pitch = (
                            root if j < 12 or rng.random() < 0.65 else root + (12 if drop else 7)
                        )
                        add(bass, tick, min(3, gap) * STEP - 18, pitch, 110 if drop else 93)
                if hit[5] and (not quiet or b % 2 == 1):
                    arp_index = 7 - j % 8 if returning and b % 4 >= 2 else j % 8
                    pitch = arp_notes[shape[arp_index]] + 12
                    add(arp, tick, 87, pitch, 62 + 10 * pulse)
                if (
                    hit[6]
                    and not (profile_key == "melodic-dubstep" and drop)
                    and name in ("Verse", "Drop", "Chorus", "Build")
                ):
                    for p in voices[:3]:
                        add(stabs, tick, 107, p, 78 if drop else 66)
            if name in themes:
                if ensemble:
                    for track, line, vel in zip(parts[9:], trio[1:], (74, 65), strict=True):
                        for pos, p, length in line:
                            if pos // 16 == b % 4:
                                add(
                                    track,
                                    start + pos % 16 * STEP,
                                    length * STEP - 24,
                                    p,
                                    vel + 4 * (pos % 4 == 0),
                                )
                for pos, pitch, length in phrase:
                    if pos // 16 != b % 4 or (
                        name == "Verse" and b % 4 == 1 and not (manual and phrase is manual)
                    ):
                        continue
                    add(
                        lead,
                        start + (pos % 16) * STEP,
                        length * STEP - 16,
                        pitch,
                        99 if drop else 88,
                    )
        section["notes"] = {
            t.name: len(t.notes) - n for t, n in zip(parts, section.pop("attacks_before"))
        }
    if expr:
        from dataclasses import replace

        gains = [1 + 0.28 * expr.energy(i, bars) for i in range(bars)]
        for t in parts:
            t.notes = [
                replace(n, velocity=max(1, min(127, round(n.velocity * gains[n.start // BAR]))))
                for n in t.notes
            ]
    pad.notes.sort()
    return Project(480, [conductor, *parts]), dict(
        personal_composer=composer.report() if composer else None,
        sections=sections,
        chords=chordsets,
        hooks=themes,
        hook_composer=picker.report if picker else None,
        composer=VERSION if ensemble else None,
        lead_memory=calls,
        musical_memory=dict(strength=bank.strength, events=bank.events) if bank else None,
        scale_mode=scale_mode,
        motif=MOTIF_SCHEMA if motif is not None else None,
        arranger=SCHEMA if arranger is not None else "legacy",
        chart=chart,
        voicings=voicings,
        form=form_source,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)

    options(parser)
    parser.add_argument(
        "--preference-strength", type=int, nargs=4, metavar=("MELODY", "RHYTHM", "PARTS", "FORM")
    )
    parser.add_argument("--library", type=Path)
    parser.add_argument("--intent", type=json.loads)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--ratings", type=Path)
    parser.add_argument(
        "--arc", choices=["classic", "climb", "waves", "dialogue"], default="classic"
    )
    parser.add_argument("--director", choices=["balanced", "theme", "dance"])
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--scale", choices=tuple(SCALES))
    parser.add_argument("--memory", type=int, default=70, help="Theme recall, 0 (legacy) to 100")
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--arrangement-profile", type=Path)
    parser.add_argument("--hook-feedback", type=Path)
    parser.add_argument("--chosen-hook", type=Path)
    parser.add_argument("--hooks", type=int, choices=[0, 2, 4, 8], default=None)
    parser.add_argument("--no-relay", action="store_true")
    parser.add_argument("--motif", type=Path)
    parser.add_argument("--arranger", type=Path)
    parser.add_argument("--sections", type=Path)
    parser.add_argument("--legacy-form", action="store_true")
    parser.add_argument("--planner", type=Path, default=Path("runs/planner-v2.pt"))
    parser.add_argument("--groove", type=Path, default=Path("runs/groove-v1.pt"))
    parser.add_argument("--model", type=Path, default=Path("runs/mixed-v2.int8.onnx"))
    parser.add_argument("--style", choices=STYLES)
    parser.add_argument("--trap-influence", type=int, default=65)
    parser.add_argument("--genre", choices=tuple(GENRES))
    parser.add_argument("--composer", type=Path, default=Path("runs/composer-v4.pt"))
    parser.add_argument("--bars", type=int, default=96)
    parser.add_argument("--bpm", type=int)
    parser.add_argument("--context", type=Path)
    parser.add_argument("--replace", type=str)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--personal", type=Path)
    parser.add_argument("--expression", type=int, nargs=3, metavar=("PHRASE", "GROUP", "PEAK"))
    parser.add_argument("--influence", type=int, nargs=3, default=[70, 70, 70])
    parser.add_argument("--tonic", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--kit-folder", type=Path)
    parser.add_argument(
        "--bass-voice", choices=("sub", "growl", "wobble", "808", "reese", "neural", "fm")
    )
    parser.add_argument("--resynth", type=int, choices=range(101), metavar="0..100", default=78)
    parser.add_argument("--drum-kit", choices=["auto", "impact", "soft", "classic"], default="auto")
    parser.add_argument(
        "--synth-mode", choices=["auto", "warm", "bright", "classic"], default="auto"
    )
    parser.add_argument("--synth-width", type=int, choices=range(101), default=72, metavar="0..100")
    parser.add_argument("--synth-space", type=int, choices=range(101), default=32, metavar="0..100")
    from . import drop36

    parser.add_argument("--drop-mode", choices=drop36.MODES, default="auto")
    parser.add_argument("--drop-strength", type=int, default=75)
    parser.add_argument("--drop-profile", type=Path)
    parser.add_argument("--bass-depth", type=int, default=100)
    parser.add_argument("--bass-duck", type=int, default=60)
    parser.add_argument("--bass-lfo", type=int, choices=(0, 1, 2, 4), default=0)
    parser.add_argument("--trap-model", type=Path)
    parser.add_argument("--legacy46", action="store_true")
    from .lab54 import CONTROLS, FAMILIES

    parser.add_argument("--legacy55", action="store_true")
    parser.add_argument("--composer56", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--transitions56", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--density56", type=int, default=45, choices=range(101), metavar="0..100")
    parser.add_argument("--tension56", type=int, default=57, choices=range(101), metavar="0..100")
    parser.add_argument("--harmony-profile", type=Path)
    parser.add_argument("--legacy54", action="store_true")
    parser.add_argument("--rhythm55", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--realism55", type=int, default=72, choices=range(101), metavar="0..100")
    parser.add_argument("--realism-profile", type=Path)
    parser.add_argument("--legacy53", action="store_true")
    parser.add_argument("--phrasing54", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lab-profile", type=Path)
    parser.add_argument("--lab-family", choices=("auto", *FAMILIES), default="auto")
    for name, default in CONTROLS.items():
        parser.add_argument(
            "--" + name, type=int, choices=range(101), default=default, metavar="0..100"
        )
    parser.add_argument("--legacy52", action="store_true")
    parser.add_argument("--identity53", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--designer53", type=int, choices=range(101), default=78, metavar="0..100")
    parser.add_argument(
        "--instrument53", choices=["auto", "keys", "guitar", "bell", "strings"], default="auto"
    )
    parser.add_argument("--variation53", type=int, default=0)
    parser.add_argument("--designer-profile", type=Path)
    parser.add_argument("--voice-preset", type=Path)
    parser.add_argument("--legacy51", action="store_true")
    parser.add_argument("--phrase52", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timbre52", type=int, choices=range(101), default=90, metavar="0..100")
    parser.add_argument("--timbre-profile", type=Path)
    parser.add_argument("--legacy50", action="store_true")
    parser.add_argument("--groove51", type=int, choices=range(101), default=82, metavar="0..100")
    parser.add_argument("--palette51", type=int, choices=range(101), default=80, metavar="0..100")
    parser.add_argument("--groove-profile", type=Path)
    parser.add_argument("--legacy49", action="store_true")
    parser.add_argument("--bass50", type=int, choices=range(101), default=85, metavar="0..100")
    parser.add_argument("--drums50", type=int, choices=range(101), default=88, metavar="0..100")
    parser.add_argument("--punch-profile", type=Path)
    parser.add_argument("--legacy48", action="store_true")
    parser.add_argument("--evolution-profile", type=Path)
    parser.add_argument("--evolution", choices=["auto", "fast", "off"], default="auto")
    parser.add_argument("--legacy47", action="store_true")
    parser.add_argument("--sample-model", type=Path)
    parser.add_argument("--genre-adapter", type=Path)
    parser.add_argument("--genre-strength", type=int, default=75)
    parser.add_argument("--bass-gate", type=int, default=100)
    parser.add_argument("--reference31", type=Path)
    parser.add_argument("--ref-groove", type=int, default=None)
    parser.add_argument("--ref-sound", type=int, default=70)
    parser.add_argument("--ref-form", type=int, default=75)
    parser.add_argument("--ref-harmony", action="store_true")
    parser.add_argument("--expression-profile", type=Path)
    for name, default in [("articulation", 78), ("glide", 65), ("bend", 55)]:
        parser.add_argument(
            "--" + name, type=int, default=default, choices=range(101), metavar="0..100"
        )
    a = parser.parse_args()
    if not 0 <= a.drop_strength <= 100:
        parser.error("Развитие дропа от 0 до 100")
    drop_net = (
        drop36.load(a.drop_profile or drop36.DEFAULT)
        if a.drop_mode != "off"
        and a.drop_strength
        and not a.context
        and (a.genre in genres.PROFILES or a.drop_mode != "auto" or a.drop_profile)
        else None
    )
    if not 0 <= a.bass_depth <= 150 or not 0 <= a.bass_duck <= 100:
        parser.error("Глубина 0–150, сайдчейн 0–100")
    if a.ref_groove is None:
        a.ref_groove = a.ref_sound
    if not 0 <= a.ref_groove <= 100:
        parser.error("Ритм от 0 до 100")
    if not 0 <= a.ref_sound <= 100 or not 0 <= a.ref_form <= 100:
        parser.error("Влияние от 0 до 100")
    from . import reference31

    references = (
        reference31.load(a.reference31)
        if a.reference31 and (a.ref_sound or a.ref_form or a.ref_harmony or a.ref_groove)
        else None
    )
    audio = references.get("audio32", {}) if references else {}
    if not audio.get("form", True):
        a.ref_form = 0
    stem = references.get("stem33") if references and not a.context else None
    degrees = audio.get("degrees") if a.ref_harmony and not a.context else None
    if not 0 <= a.trap_influence <= 100:
        parser.error("--trap-influence: 0..100")
    if not 25 <= a.bass_gate <= 200 or not 0 <= a.genre_strength <= 100:
        parser.error("Bass gate 25–200, adapter strength 0–100")
    from .hook_learning import HookLearner, validate

    if a.chosen_hook and (not a.genre or a.context or a.director):
        parser.error("A chosen hook requires a new Composer track.")
    manual = (
        validate(json.loads(a.chosen_hook.read_text(encoding="utf8"))) if a.chosen_hook else None
    )
    learner = HookLearner.load(a.hook_feedback, a.genre)
    if not 0 <= a.memory <= 100:
        parser.error("--memory must be between 0 and 100")
    profile = json.loads(a.profile.read_text(encoding="utf8")) if a.profile else None
    personal = None
    if a.expression is None:
        a.expression = [70] * 3 if any(a.influence) else [0] * 3
    if a.personal and (any(a.influence) or any(a.expression)):
        from .personal import Personal

        personal = Personal(
            json.loads(a.personal.read_text(encoding="utf8")),
            *(x / 100 for x in a.influence),
            expression=[x / 100 for x in a.expression],
        )
    if a.library:
        from .model_library import active

        for key, path in active(a.library).items():
            setattr(a, key, path)
        a.library = None
    from . import genre46, trap42

    if a.trap_model and a.genre not in trap42.KEYS:
        parser.error("Trap model requires a Trap genre")
    trap_layers = (
        genre46.load(a.trap_model or (genre46.DEFAULT if a.legacy46 else genre46.CURRENT))
        if a.genre in trap42.KEYS and not a.context
        else None
    )
    ensemble = Ensemble.load(a.composer, a.genre) if a.genre else None
    a.style = a.style or (ensemble.style if ensemble else "house")
    if ensemble:
        a.scale = a.scale or ensemble.scale
    if (a.genre_adapter or a.kit_folder) and a.genre not in genres.PROFILES:
        parser.error("Choose a compatible genre")
    if a.genre in genres.PROFILES:
        ensemble.stats.update(
            gate=a.bass_gate,
            strength=a.genre_strength,
            weights=genres.load_adapter(a.genre_adapter, a.genre) if a.genre_adapter else None,
        )
    timbre = None
    if a.genre_adapter and a.genre_strength:
        from .bass import validate as check_net

        timbre = json.loads(a.genre_adapter.read_text(encoding="utf8")).get("bass29")
        if timbre is not None:
            check_net(timbre)
    if a.bpm is None:
        a.bpm = profile["bpm"] if profile else ensemble.stats["bpm"] if ensemble else 124
    if a.out.exists():
        parser.error("Choose a new output directory")
    from .cpu import threads

    torch.set_num_threads(threads())
    net = Planner()
    groove = Groove()
    for path, m in ((a.planner, net), (a.groove, groove)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if m is groove and (checkpoint["lanes"], checkpoint["styles"], checkpoint["sections"]) != (
            LANES,
            STYLES,
            SECTIONS,
        ):
            raise ValueError("Wrong groove schema")
        m.load_state_dict(checkpoint["weights"])
        m.eval()
    section_net = None
    default = Path("runs/sections-v1.pt")
    if not a.legacy_form and (a.sections or default.exists()):
        a.sections = a.sections or default
        checkpoint = torch.load(a.sections, map_location="cpu", weights_only=True)
        if checkpoint["sections"] != SECTIONS:
            raise ValueError("Wrong section schema")
        section_net = SectionNet().eval()
        section_net.load_state_dict(checkpoint["weights"])
    arranger = None
    if a.arranger:
        checkpoint = torch.load(a.arranger, map_location="cpu", weights_only=True)
        if checkpoint["schema"] != SCHEMA:
            raise ValueError("Wrong arrangement schema")
        arranger = Arrangement().eval()
        arranger.load_state_dict(checkpoint["weights"])
    if a.candidates < 1:
        parser.error("Need a positive candidate count")
    motif = None
    if a.motif:
        if arranger is None:
            parser.error("--motif requires --arranger")
        checkpoint = torch.load(a.motif, map_location="cpu", weights_only=True)
        if checkpoint["schema"] != MOTIF_SCHEMA:
            raise ValueError("Wrong motif schema")
        motif = MotifNet().eval()
        motif.load_state_dict(checkpoint["weights"])
    context = None
    if a.context:
        from .guide import extract

        context = extract(Project.load(a.context), a.replace, a.bars)
    from .arrangement_learning import ArrangementLearner, Pins

    if a.pins and (a.context or not ensemble):
        parser.error("Закрепление доступно для полной аранжировки Composer.")
    pins = Pins(a.pins, a.bars, PARTS + EXTRA) if a.pins else None
    if pins and pins.lead and manual:
        parser.error("Для замены мотива открепите мелодию.")
    learned = (
        ArrangementLearner(json.loads(a.arrangement_profile.read_text(encoding="utf8")), a.genre)
        if a.arrangement_profile
        else None
    )
    engine = Engine(a.model)
    now = time.perf_counter()

    from .personal_composer import PersonalComposer, history

    feedback = history(a)
    composer = PersonalComposer(feedback[0], a.preference_strength or [70] * 4, a.intent)

    def forms(seed):
        choices = [
            structure(
                Sampler(seed + offset, 1.0, 8, 0.92).rng,
                a.bars // 4,
                section_net,
                ensemble.stats if ensemble else None,
            )
            for offset in (0, 100003, 200003)
        ]

        if references and a.ref_form and not pins and not context:
            return [reference31.align(plan, references, a.ref_form) for plan in choices]
        return choices

    def generate(seed, planned=None):
        decision = None
        saved_form = learned.plan(a.bars) if learned and not context and not pins else None
        planned = saved_form or planned
        if planned is None and composer.planning and not context:
            from .director import plan_form

            planned, decision = plan_form(
                forms(seed), "balanced", personal.expression if personal else None, [], composer
            )

        if references and a.ref_form and planned is None and not context and not pins:
            planned = forms(seed)[0]
        player = None
        if trap_layers:
            player_class = (
                genre46.Player if isinstance(trap_layers, genre46.Model) else trap42.Player
            )
            player = player_class(trap_layers, a.genre, seed, a.bpm)
            ensemble.stats["player42"] = player
        song, report = build(
            net,
            groove,
            engine,
            a.style,
            a.bars,
            a.bpm,
            a.tonic,
            seed,
            section_net,
            arranger,
            profile,
            a.scale,
            motif,
            ensemble,
            context,
            personal,
            planned,
            composer,
            a.memory,
            a.hooks if a.hooks is not None else (4 if a.memory else 0),
            not a.no_relay,
            learner,
            manual,
            pins,
            degrees,
            stem["transitions"] if stem and a.ref_harmony else None,
        )
        if a.genre in genres.CATALOG:
            if a.harmony_profile and not context:
                report["_harmony_profile"] = a.harmony_profile
            if a.realism_profile and not context:
                report["_realism_profile"] = a.realism_profile
            if a.lab_profile and not context:
                report["_lab_profile"] = a.lab_profile
            if a.designer_profile and not context:
                report["_designer_profile"] = a.designer_profile
            if a.voice_preset and not context:
                report["_voice_preset"] = a.voice_preset
            if a.timbre_profile and not context:
                report["_timbre_profile"] = a.timbre_profile
            if a.groove_profile and not context:
                report["_groove_profile"] = a.groove_profile
            if a.punch_profile and not context:
                report["_punch_profile"] = a.punch_profile
            if not context:
                from .identity41 import shape

                if getattr(player, "colors", None):
                    report["_develop47"] = True
                shape(
                    song,
                    report,
                    a.genre,
                    seed,
                    a.trap_influence,
                    pins.ids if pins else [],
                    bool(manual),
                    player.lines if player else None,
                )
                report.pop("_develop47", None)
                if player:
                    report["kit43"] = player.kit
                    report["trap42"] = dict(bars=len(player.lines), custom=bool(a.trap_model))
                    if isinstance(player, genre46.Player):
                        report["genre46"] = dict(
                            adapter=a.genre,
                            history=player.layers.depth,
                            transitions=player.transitions,
                            reselected=player.replaced,
                        )
                        if player.colors:
                            report["melody47"] = dict(
                                recalls=player.recalls, colors=player.colors, manual=bool(manual)
                            )
                    ensemble.stats.pop("player42", None)
            report["_synth35"] = (
                references.get("bass35") if references else None,
                a.ref_sound,
                (a.bass_depth, a.bass_duck, a.bass_lfo),
            )
            if a.articulation and not a.context and a.synth_mode != "classic":
                report["_expression39"] = (a.expression_profile, a.articulation, a.glide, a.bend)
            report["_synth38"] = (
                a.synth_mode,
                a.synth_width,
                a.synth_space,
                references.get("synth38") if references else None,
                a.ref_sound,
            )
            report["_sound37"] = (
                a.resynth,
                a.drum_kit,
                references.get("spectrum37") if references else None,
            )
            if (
                not (a.legacy46 or a.legacy47 or a.context)
                and a.genre in trap42.KEYS
                and a.drum_kit == "auto"
            ):
                report["_sample48"] = a.sample_model
                report["_fx48"] = a.drop_strength / 100 if a.drop_mode != "off" else 0
            report["_sound29"] = (a.kit_folder, timbre, a.bass_voice)
            report["_synth_genre"] = a.genre
        if a.genre in genres.PROFILES:
            report["genre_core"] = dict(
                genre=a.genre,
                grid=48,
                bass=genres.PROFILES[a.genre]["bass"],
                gate=a.bass_gate,
                adapter_strength=a.genre_strength if a.genre_adapter else 0,
            )
        if pins:
            report["_pins"] = pins
            report["pinned"] = pins.ids
            pins.restore(song)
        if learned and (learned.predictions or learned.sounds):
            learned.apply(song, report)
        if pins or learned or "identity41" in report:
            for section in report["sections"]:
                first = section["first_bar"] - 1
                section["notes"] = {
                    t.name: sum(first <= n.start // BAR < first + section["bars"] for n in t.notes)
                    for t in song.tracks[1:]
                }
        if references and not context:
            if stem:
                from .stem33 import condition

                if "groove34" in references and a.ref_groove:
                    from .groove34 import arrange

                    moved = arrange(
                        song,
                        report["sections"],
                        references["groove34"],
                        a.ref_groove,
                        pins.ids if pins else [],
                        seed,
                    )
                    report["groove34"] = dict(
                        zip(("kick", "snare", "hats", "bass"), moved, strict=True)
                    )
                condition(song, stem, a.ref_groove, pins.ids if pins else [])
                report["stem33"] = dict(
                    accents=a.ref_groove,
                    activity=stem["activity"],
                    transitions=bool(a.ref_harmony and any(map(any, stem["transitions"]))),
                )
            if a.ref_form:
                reference31.dynamics(song, references, a.ref_form, pins.ids if pins else [])
            report["reference31"] = dict(
                files=references["files"],
                sound=a.ref_sound,
                structure=a.ref_form,
                locked=bool(pins or saved_form),
            )
            if a.ref_form and not pins and not saved_form:
                report["form"] = "Neural Reference"
            if audio:
                report["audio32"] = dict(
                    bpm=audio.get("bpm"),
                    key=audio.get("key"),
                    chords=audio.get("chords", []),
                    harmony=degrees is not None,
                    roles=list(audio.get("targets", {})),
                )
            if a.ref_sound and audio.get("targets"):
                report["_tracks32"] = (audio["targets"], a.ref_sound)
            if a.ref_sound and audio.get("global_mix", True):
                report["_mix31"] = (references["target"], a.ref_sound)
        if drop_net is not None:
            drop36.plan(
                song,
                report,
                drop_net,
                a.drop_mode,
                a.drop_strength,
                seed,
                pins.ids if pins else [],
                bool(manual),
            )
        if report.get("hook_composer"):
            report["hook_composer"].update(genre=a.genre, tonic=a.tonic, scale=a.scale)
        if decision is not None:
            report["planning"] = decision
        return song, report

    if a.director:
        from .director import direct

        direct(generate, a, personal.expression if personal else None, forms, composer, feedback)
        return
    project, report = select(generate, a.seed, a.candidates)
    print("Selected seed", report["critic"]["selected_seed"])
    report["style_encoder"] = bool(personal and personal.expression)
    a.personal = bool(personal)
    report.update(
        profile=profile,
        settings={
            k: v
            for k, v in vars(a).items()
            if k
            not in (
                "expression_profile",
                "drop_profile",
                "reference31",
                "kit_folder",
                "harmony_profile",
                "realism_profile",
                "lab_profile",
                "designer_profile",
                "voice_preset",
                "timbre_profile",
                "groove_profile",
                "punch_profile",
                "evolution_profile",
                "sample_model",
                "genre_adapter",
                "trap_model",
                "ratings",
                "pairs",
                "hook_feedback",
                "chosen_hook",
                "pins",
                "arrangement_profile",
            )
        },
        compute_seconds=time.perf_counter() - now,
    )
    print(report["compute_seconds"], [(s["first_bar"], s["name"]) for s in report["sections"]])

    from .evolution49 import choose

    project = choose(project, report, a)
    report["compute_seconds"] = time.perf_counter() - now
    render(project, report, a.out, a.feel, a.swing, a.sound)


if __name__ == "__main__":
    main()
