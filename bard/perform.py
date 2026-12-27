"""Apply expressive performance and optional SoundCraft design to a Bard project."""

import argparse
import json
from pathlib import Path

from .core import Project
from .design import PALETTES, design
from .performance import humanize
from .soundcraft import LEVELS, SYNTHS


def options(parser):
    parser.add_argument("--feel", type=float, default=0)
    parser.add_argument("--swing", type=float, default=50)
    parser.add_argument("--sound", choices=PALETTES)


def render(project, report, directory, feel, swing, sound):
    if directory.exists():
        raise FileExistsError(directory)
    if report.get("performance"):
        raise ValueError("Use a quantized original to avoid double humanization")
    seed = report.get("critic", {}).get("selected_seed", report["settings"]["seed"])
    selected = report.get("hook_composer") or {}
    locked = selected.get("manual")
    if locked:
        lead = next(t for t in project.tracks if t.role == "lead")
        start = (selected["bar"] - 1) * project.ppq * 4
        end = start + project.ppq * 16
        original = [n for n in lead.notes if start <= n.start < end]
    pins = report.pop("_pins", None)
    from . import designer53, harmony56, lab54, realism55, timbre52

    timbre52.arrange(project, report, seed)
    designer53.arrange(project, report)
    lab54.arrange(project, report)
    realism55.arrange(project, report)
    harmony56.arrange(project, report)
    humanize(project, report["sections"], seed, feel, swing)
    if locked:
        lead.notes = sorted(original + [n for n in lead.notes if not start <= n.start < end])
    if pins:
        pins.restore(project)
    from . import groove51

    groove51.apply(project, report, seed)
    from .punch50 import apply as punch

    lanes50 = punch(project, report) if "_sound29" in report else {}
    report.pop("_punch_profile", None)
    expression = {}
    if "_expression39" in report:
        from . import expression39

        path39, amount39, glide39, bend39 = report.pop("_expression39")
        expression = expression39.apply(
            project,
            report,
            expression39.load(path39 or expression39.DEFAULT),
            amount39,
            glide39,
            bend39,
            pins.ids if pins else [],
            locked,
        )
    if feel or swing != 50:
        report["performance"] = dict(amount=feel, swing=swing, seed=seed)
    plan = design(project, report, sound, SYNTHS, LEVELS) if sound else None
    if plan:
        report["sound_palette"] = plan["palette"]
    directory.mkdir(parents=True)
    project.save(directory / "track.bard", hook_composer=report.get("hook_composer"))
    if pins:
        pins.save(directory / "track.bard")
    if report.get("learned_sounds"):
        path = directory / "track.bard"
        data = json.loads(path.read_text(encoding="utf8"))
        for track, preset in report["learned_sounds"].items():
            data.setdefault("studio_mix", {}).setdefault(track, {"instrument": preset})
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    if "_sound29" in report:
        from .bass import design as bass_design
        from .kits import kit

        folder, net, override = report.pop("_sound29")
        depth37, kit37, spectrum37 = report.pop("_sound37", (0, "classic", None))
        synth_cfg = report.pop("_synth35", None)
        path = directory / "track.bard"
        data = json.loads(path.read_text(encoding="utf8"))
        mix = data.setdefault("studio_mix", {})
        core = report.get("genre_core") or dict(
            genre=report.get("_synth_genre"), adapter_strength=0
        )
        report.pop("_synth_genre", None)
        key = core["genre"]
        selected = None
        if "_sample48" in report:
            from .sample48 import select as select_kit

            selected = select_kit(key, folder, seed, report.pop("_sample48"), report)
            folder = None
        used = {}
        for i, sample in enumerate(
            kit(key, folder, seed, kit37, report.get("kit43"), selected)
            if "genre_core" in report
            else [],
            1,
        ):
            if i in data.get("pinned", []) or str(i) in mix:
                continue
            mix[str(i)] = dict(instrument="sample", sample=sample)
            used[str(i)] = sample["name"]
            if selected and i in (2, 3, 4):
                # Keep low-end anchors dry. Vary the room send by section.
                base = {"dark-trap": 0.42, "trap": 0.27, "hard-trap": 0.16, "trap-metal": 0.19}[key]
                send = base * (0.85, 0.34, 1)[i - 2]
                data["tracks"][i].setdefault("curves", {})["room48"] = [
                    dict(
                        tick=(s["first_bar"] - 1) * 1920,
                        value=round(send * (0.68 if s["name"] == "Drop" else 1), 4),
                    )
                    for s in report["sections"]
                ]

        if 5 not in data.get("pinned", []):
            preset, curves = bass_design(
                project.tracks[5],
                report["sections"],
                key,
                net,
                core["adapter_strength"],
                override
                or {
                    "trap": "808",
                    "dark-trap": "808",
                    "hard-trap": "808",
                    "trap-metal": "growl",
                    "deep-house": "sub",
                    "techno": "wobble",
                    "trance": "reese",
                    "dnb": "growl",
                    "tech-house": "808",
                }.get(key),
            )
            if "5" not in mix or override:
                if synth_cfg and curves:
                    from .synth35 import design as patch

                    source, amount, controls = synth_cfg
                    generated = override in (None, "neural", "fm") and not (
                        key in ("trap", "dark-trap", "hard-trap", "trap-metal")
                        and not override
                        and not (source and amount)
                    )
                    modulation = patch(
                        project.tracks[5],
                        project.tracks[1],
                        report["sections"],
                        curves,
                        preset if preset != "neural" else "wobble",
                        seed,
                        source if generated else None,
                        amount,
                        controls,
                    )
                    if generated:
                        curves = modulation
                        preset = "neural"
                        if depth37:
                            from .resynth37 import design as spectral_design

                            curves.update(spectral_design(key, spectrum37, amount, depth37))
                            report["resynth37"] = dict(
                                depth=depth37, reference=spectrum37 is not None and amount > 0
                            )
                    else:
                        curves.update({k: modulation[k] for k in ("duck", "release")})
                    report["synth35"] = dict(
                        instrument=preset,
                        reference=source is not None and amount > 0 and preset == "neural",
                        controls=controls,
                    )
                mix.setdefault("5", {})["instrument"] = preset
                if (
                    report.get("melody47")
                    and not override
                    and preset in ("808", "growl")
                    and net is None
                ):
                    curves["edge47"] = [
                        dict(tick=k * 1920, value=round(color[2], 5))
                        for k, color in enumerate(report["melody47"]["colors"])
                    ]
                if selected and "edge47" in curves:
                    curves["sub48"] = [
                        dict(
                            tick=0,
                            value={
                                "trap": 0.62,
                                "dark-trap": 0.79,
                                "hard-trap": 0.55,
                                "trap-metal": 0.39,
                            }[key],
                        )
                    ]
                data["tracks"][5]["curves"] = curves
        for index, curves39 in expression.items():
            data["tracks"][index].setdefault("curves", {}).update(curves39)
        if "_synth38" in report:
            from .synth38 import design as synth_design

            synth_design(data, report, *report.pop("_synth38"))
        groove51.palette(project, data, report, seed)
        timbre52.design(data, report, seed)
        designer53.design(project, data, report, seed, directory)
        lab54.design(data, report)
        for i, lanes in lanes50.items():
            data["tracks"][i].setdefault("curves", {}).update(lanes)
        realism55.design(data, report)
        amount48 = report.pop("_fx48", 0)
        if selected and amount48 and 4 not in data.get("pinned", []) and "4" in used:
            times = {}
            for section in report["sections"]:
                tick = (section["first_bar"] - 1) * 1920
                if section["name"] == "Drop" and tick >= 1920:
                    times.update({tick - 1920: 0, tick - 40: amount48, tick: 0})
            if times:
                curves = data["tracks"][4].setdefault("curves", {})
                curves["rise"] = [dict(tick=t, value=v) for t, v in sorted(times.items())]
                curves["reverse48"] = [dict(tick=0, value=0.64 * amount48)]
                curves["impact48"] = [dict(tick=0, value=0.74 * amount48)]
        report["sound29"] = dict(
            samples=used, bass=mix.get("5", {}).get("instrument"), personal=net is not None
        )
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    if report.get("drop36"):
        from .drop36 import automate

        path = directory / "track.bard"
        data = json.loads(path.read_text(encoding="utf8"))
        automate(data, report)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    if "_mix31" in report:
        from .reference31 import calibrate

        path = directory / "track.bard"
        data = json.loads(path.read_text(encoding="utf8"))
        report["reference31"]["match"] = calibrate(project, path, data, *report.pop("_mix31"))
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    if "_tracks32" in report:
        from .audio32 import apply_tracks

        path = directory / "track.bard"
        data = json.loads(path.read_text(encoding="utf8"))
        apply_tracks(data, *report.pop("_tracks32"))
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    # The Studio project keeps editable curves. Materialize them only for MIDI.
    from .expression39 import midi_events

    saved = json.loads((directory / "track.bard").read_text(encoding="utf8"))
    for t, raw in zip(project.tracks, saved["tracks"], strict=True):
        if t.notes:
            t.events.extend(midi_events(raw.get("curves", {}), t.notes[0].channel))
    project.midi(directory / "track.mid")
    (directory / "arrangement.json").write_text(json.dumps(report, default=str, indent=2))
    stems = directory / "parts"
    stems.mkdir()
    for i, t in enumerate(project.tracks[1:], 1):
        Project(project.ppq, [project.tracks[0], t]).midi(stems / f"{i:02}-{t.name}.mid")

    if plan:
        (directory / "sound.json").write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    options(p)
    args = p.parse_args()
    project = Project.load(args.source / "track.bard")
    report = json.loads((args.source / "arrangement.json").read_text())
    render(project, report, args.out, args.feel, args.swing, args.sound)
