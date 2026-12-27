"""Plan, revise and rank complete arrangements without mutating the user's project."""

import json
import time
from dataclasses import replace

from .core import Note
from .critic import WEIGHTS, score
from .neural_critic import AXES
from .neural_critic import assess as neural_score
from .perform import render
from .performance import humanize
from .personal_composer import history
from .score_review import clashes

BAR = 1920
FOCUS = ("Verse", "Chorus", "Drop")
PRIORITIES = {
    "balanced": WEIGHTS,
    "theme": dict(WEIGHTS, contour=19, motifs=28, bass_kick=5, contrast=6, rhythm=7),
    "dance": dict(WEIGHTS, contour=7, motifs=10, bass_kick=22, contrast=16),
}


def plan_form(proposals, priority, expression, previous, composer=None):
    """Pick a complete form before generating parts, discouraging repeated layouts."""
    energy = {
        "Intro": 0.18,
        "Verse": 0.5,
        "Chorus": 0.8,
        "Build": 0.68,
        "Drop": 1.0,
        "Breakdown": 0.22,
        "Outro": 0.2,
    }

    def form_score(sections):
        bars = sum(s["bars"] for s in sections)
        envelope = [energy[s["name"]] for s in sections for _ in range(s["bars"])]
        shares = {
            name: sum(s["bars"] for s in sections if s["name"] == name) / bars for name in energy
        }
        value = 1.0 - abs(shares["Intro"] + shares["Outro"] - 0.15)
        if priority == "theme":
            value += shares["Chorus"] + shares["Verse"]
        elif priority == "dance":
            value += shares["Drop"] + 0.5 * shares["Build"]
        else:
            value -= abs(shares["Chorus"] - shares["Drop"])
        if expression is not None:
            value += (
                sum((level - 0.5) * expression.energy(i, bars) for i, level in enumerate(envelope))
                * 3
                / bars
            )
        if composer and composer.planning:
            value += composer.plan_bonus(envelope)
        if previous:
            nearest = min(
                sum(a != b for a, b in zip(envelope, old, strict=True)) / bars for old in previous
            )
            value += 0.4 * nearest - 0.35 * (nearest == 0)
        return round(value, 6), envelope

    scores = [form_score(s) for s in proposals]
    winner = max(range(len(scores)), key=lambda i: scores[i][0])
    previous.append(scores[winner][1])
    return proposals[winner], dict(chosen=winner, scores=[s[0] for s in scores])


def audition(song, report, seed, feel, swing):
    # Shallow copies are sufficient: performance replaces lists of immutable notes.
    take = replace(song, tracks=[replace(t, notes=t.notes.copy()) for t in song.tracks])
    humanize(take, report["sections"], seed, feel, swing)
    if report.get("_pins"):
        report["_pins"].restore(take)
    return take


def evaluate(song, report, seed, feel, swing, priority, expression=None, listener=None):
    take = audition(song, report, seed, feel, swing)
    components = score(take, dict(report, performance=True))["components"]
    weights = PRIORITIES[priority]
    total = sum(weights[k] * v for k, v in components.items())
    conflicts = sum(1 for _ in clashes(take))
    fit = None
    if expression is not None:
        import numpy as np

        from .style_encoder import describe, timeline

        actual, mask = describe(timeline(take))
        active = mask & (np.abs(expression.features) > 0.03)
        if active.any():
            fit = round(
                float(1 - np.mean(np.abs(actual[active] - expression.features[active])) / 2), 4
            )
            total = 0.90 * total + 10 * fit
    neural = neural_score(take, len(report["chart"]), components, listener, report["sections"])
    total = 0.75 * total + 25 * sum(neural[k] for k in AXES) / len(AXES) + neural["adjustment"]
    return dict(
        neural=neural,
        total=round(min(100, max(0, total - min(6, conflicts * 32 / len(report["chart"])))), 2),
        conflicts=conflicts,
        components=components,
        style=fit,
    )


def focus_bars(report):
    for section in report["sections"]:
        if section["name"] in FOCUS:
            first = section["first_bar"] - 1
            yield from range(first, first + section["bars"])


def substitute(song, part, notes):
    return replace(
        song, tracks=[replace(t, notes=sorted(notes)) if t is part else t for t in song.tracks]
    )


def align_bass(song, report):
    bass = next(t for t in song.tracks if t.name == "Synth Bass")
    kicks = next(t for t in song.tracks if t.name == "Kick")
    attacks = {n.start for n in bass.notes}
    notes = bass.notes.copy()
    changed = 0
    for bar in focus_bars(report):
        left = bar * BAR
        beats = [n.start for n in kicks.notes if left <= n.start < left + BAR]
        if not beats or attacks.intersection(beats):
            continue
        # Preserve syncopation: add at most one short root on a vacant kick.
        for start in beats:
            stop = min(start + 102, left + BAR)
            if any(n.start < stop and n.end > start for n in bass.notes):
                continue
            root = report["chart"][bar][0]
            pitch = min(range(32, 52), key=lambda p: abs(p - 41) if p % 12 == root else 100)
            notes.append(Note(start, stop, pitch, 87, bass.notes[0].channel if bass.notes else 0))
            changed += 1
            break
    return substitute(song, bass, notes), changed


def tune(song, report):
    result = song
    changed = 0
    for t in song.tracks:
        if t.role not in ("lead", "counter", "inner", "bass"):
            continue
        notes = []
        for n in sorted(t.notes):
            chord = report["chart"][n.start // BAR]
            if n.start % 480 == 0 and n.pitch % 12 not in chord:
                pool = [
                    p for p in range(max(0, n.pitch - 4), min(128, n.pitch + 5)) if p % 12 in chord
                ]
                if pool:
                    n = replace(n, pitch=min(pool, key=lambda p: abs(p - n.pitch)))
                    changed += 1
            notes.append(n)
        result = substitute(result, t, notes)
    return result, changed


def contour(song, report):
    t = next(t for t in song.tracks if t.name == "Lead")
    notes = []
    changed = 0
    for n in sorted(t.notes):
        if notes and n.start - notes[-1].start < BAR:
            last = notes[-1].pitch
            leap = abs(n.pitch - last) > 9
            stuck = (
                len(notes) >= 3
                and all(p.pitch == n.pitch for p in notes[-3:])
                and n.start % BAR != 0
            )
            if leap or stuck:
                chord = report["chart"][n.start // BAR]
                pool = [p for p in range(70, 86) if p % 12 in chord and 1 <= abs(p - last) <= 7]
                if pool:
                    n = replace(
                        n, pitch=min(pool, key=lambda p: abs(p - last) + 0.35 * abs(p - n.pitch))
                    )
                    changed += 1
        notes.append(n)
    return substitute(song, t, notes), changed


def recall(song, report):
    lead = next(t for t in song.tracks if t.name == "Lead")
    starts = {n.start: n for n in lead.notes}
    calls = {}
    changed = 0
    for s in report["sections"]:
        if s["name"] not in FOCUS:
            continue
        first = s["first_bar"] - 1
        original = calls.setdefault(s["name"], first)
        for bar in range(first, first + s["bars"], 4):
            if bar == original:
                continue
            for pos in range(0, 2 * BAR, 120):
                src = starts.get(original * BAR + pos)
                dest = starts.get(bar * BAR + pos)
                if (
                    src
                    and dest
                    and src.pitch != dest.pitch
                    and src.pitch % 12 in report["chart"][dest.start // BAR]
                ):
                    starts[dest.start] = replace(dest, pitch=src.pitch)
                    changed += 1
    return substitute(song, lead, list(starts.values())), changed


def contrast(song, report):
    hats = next(t for t in song.tracks if t.name == "Hats")
    quiet = set()
    for s in report["sections"]:
        if s["name"] == "Breakdown":
            quiet.update(range(s["first_bar"] - 1, s["first_bar"] - 1 + s["bars"]))
    notes = [n for n in hats.notes if n.start // BAR not in quiet or n.start % 240 == 0]
    return substitute(song, hats, notes), len(hats.notes) - len(notes)


PASSES = [
    ("harmony", 0.998, tune),
    ("motifs", 0.78, recall),
    ("contour", 0.88, contour),
    ("bass_kick", 0.85, align_bass),
    ("contrast", 0.96, contrast),
]


def improve(song, report, seed, feel, swing, priority, expression=None, listener=None):
    def assess(take):
        return evaluate(take, report, seed, feel, swing, priority, expression, listener)

    before = current = assess(song)
    log = []
    for key, threshold, edit in PASSES:
        if current["components"][key] >= threshold:
            continue
        trial, n = edit(song, report)
        if report.get("_pins"):
            report["_pins"].restore(trial)
        if not n:
            continue
        after = assess(trial)
        keep = (
            after["total"] > current["total"]
            and after["conflicts"] <= current["conflicts"]
            and after["components"]["harmony"] >= current["components"]["harmony"]
            and after["components"][key] > current["components"][key]
        )
        log.append(
            dict(metric=key, notes=n, accepted=keep, before=current["total"], after=after["total"])
        )
        if keep:
            song, current = trial, after
    return song, dict(seed=seed, before=before, final=current, edits=log)


def direct(generate, args, expression=None, forms=None, composer=None, feedback=None):
    if not 3 <= args.candidates <= 8 or args.context:
        raise ValueError("Для Song Director нужны 3–8 новых аранжировок.")
    listener, ratings_count, pairs_count = feedback or history(args)
    root = args.out
    root.mkdir(parents=True, exist_ok=False)

    def progress(text):
        tmp = root / "progress.tmp"
        tmp.write_text(text, encoding="utf8")
        try:
            tmp.replace(root / "progress.txt")
        except PermissionError:
            # Windows can briefly lock the previous update while the UI reads it.
            pass

    results = []
    best = []
    previous = []
    for i in range(args.candidates):
        seed = args.seed + i
        started = time.perf_counter()
        progress(f"Планирую секции и партии · {i + 1} из {args.candidates}")
        if forms is not None:
            plan, decision = plan_form(forms(seed), args.director, expression, previous, composer)
            progress(f"Создаю аранжировку · {i + 1} из {args.candidates}")
            song, report = generate(seed, plan)
            report["planning"] = decision
        else:
            song, report = generate(seed)
        progress(f"Проверяю и исправляю · {i + 1} из {args.candidates}")
        arc = getattr(args, "arc", "classic")
        if arc != "classic":
            from .dynamics import shape

            options = []
            for depth in (0.28, 0.57):
                trial, cues = shape(song, report["sections"], arc, depth)
                if report.get("_pins"):
                    report["_pins"].restore(trial)
                scorecard = evaluate(
                    trial, report, seed, args.feel, args.swing, args.director, expression, listener
                )
                neural = scorecard["neural"]
                options.append((neural["development"] + neural["interaction"], trial, cues))
            _, song, report["direction"] = max(options, key=lambda x: x[0])
        song, result = improve(
            song, report, seed, args.feel, args.swing, args.director, expression, listener
        )
        result["sections"] = [
            {k: s[k] for k in ("name", "first_bar", "bars")} for s in report["sections"]
        ]
        if arc != "classic":
            result["peak_bar"] = report["direction"]["peak_bar"]
            result["arc"] = arc
        results.append(result)
        report.update(
            settings={
                **{
                    k: v
                    for k, v in vars(args).items()
                    if k
                    not in (
                        "expression_profile",
                        "drop_profile",
                        "reference31",
                        "kit_folder",
                        "sample_model",
                        "trap_model",
                        "harmony_profile",
                        "realism_profile",
                        "lab_profile",
                        "designer_profile",
                        "voice_preset",
                        "timbre_profile",
                        "groove_profile",
                        "punch_profile",
                        "evolution_profile",
                        "genre_adapter",
                        "ratings",
                        "pairs",
                        "pins",
                        "arrangement_profile",
                        "hook_feedback",
                        "chosen_hook",
                    )
                },
                "personal": bool(args.personal),
                "seed": seed,
            },
            style_encoder=expression is not None,
            compute_seconds=time.perf_counter() - started,
        )
        best.append((result, song, report))
        best.sort(key=lambda v: (-v[0]["final"]["total"], v[0]["seed"]))
        best = best[:3]
    progress("Сохраняю три лучших проекта и MIDI…")
    finalists = []
    for rank, (result, song, report) in enumerate(best, 1):
        seed = result["seed"]
        for s in report["sections"]:
            first = (s["first_bar"] - 1) * BAR
            s["notes"] = {
                t.name: sum(first <= n.start < first + s["bars"] * BAR for n in t.notes)
                for t in song.tracks[1:]
            }
        report["critic"] = dict(
            version=4,
            neural_weight=0.25,
            ratings_used=ratings_count,
            pairs_used=pairs_count,
            weights=PRIORITIES[args.director],
            selected_seed=seed,
            candidates=[dict(seed=r["seed"], **r["final"]) for r in results],
        )
        report["director"] = dict(priority=args.director, **result)
        from .evolution49 import choose

        song = choose(song, report, args)
        render(song, report, root / f"rank-{rank}", args.feel, args.swing, args.sound)
        finalists.append(result)
    manifest = dict(
        version=3,
        ratings_used=ratings_count,
        pairs_used=pairs_count,
        priority=args.director,
        candidates=results,
        finalists=finalists,
    )
    progress("Готово")
    (root / "director.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest
