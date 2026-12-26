"""Create and verify an editable SoundCraft arrangement with built-in instruments."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from .core import Project, read
from .design import verify

SYNTHS = {
    "Countermelody": dict(
        osc1_wave=1,
        osc2_wave=0,
        osc_mix=20,
        cutoff=1950,
        amp_attack=18,
        amp_decay=160,
        amp_sustain=53,
        amp_release=115,
    ),
    "Inner Voice": dict(
        osc1_wave=0,
        osc2_wave=1,
        osc_mix=12,
        cutoff=940,
        amp_attack=42,
        amp_decay=210,
        amp_sustain=47,
        amp_release=99,
    ),
    "Synth Bass": dict(
        osc1_wave=2,
        osc2_wave=0,
        osc_mix=23,
        cutoff=560,
        amp_attack=2,
        amp_decay=145,
        amp_sustain=62,
        amp_release=48,
    ),
    "Arpeggio": dict(
        osc1_wave=3,
        osc2_wave=1,
        osc_mix=18,
        cutoff=3200,
        amp_attack=2,
        amp_decay=85,
        amp_sustain=18,
        amp_release=85,
    ),
    "Synth Stabs": dict(
        osc1_wave=0,
        osc2_wave=1,
        osc_mix=25,
        cutoff=1350,
        amp_attack=4,
        amp_decay=100,
        amp_sustain=29,
        amp_release=92,
    ),
    "Lead": dict(
        osc1_wave=3,
        osc2_wave=0,
        osc_mix=30,
        cutoff=2700,
        amp_attack=9,
        amp_decay=155,
        amp_sustain=61,
        amp_release=115,
    ),
    "Atmosphere": dict(
        osc1_wave=3,
        osc2_wave=0,
        osc_mix=28,
        osc2_detune=13,
        cutoff=1100,
        amp_attack=215,
        amp_decay=400,
        amp_sustain=73,
        amp_release=380,
    ),
}
LEVELS = {
    "Countermelody": -14,
    "Inner Voice": -17,
    "Kick": -3,
    "Snare": -7,
    "Hats": -11,
    "Percussion": -11,
    "Synth Bass": -7,
    "Arpeggio": -13,
    "Synth Stabs": -14,
    "Lead": -9,
    "Atmosphere": -15,
}


def export(directory, cli):
    def run(*args):
        return subprocess.check_output([cli, "run", *args], encoding="utf8")

    def cmd(command, **args):
        return ["--cmd", command + "=" + json.dumps(args, separators=(",", ":"))]

    project = Project.load(directory / "track.bard")
    midi = directory / "track.mid"
    out = directory / "track.scraft"
    if out.exists():
        raise FileExistsError(out)
    if [t.notes for t in read(midi).tracks] != [t.notes for t in project.tracks]:
        raise ValueError("MIDI differs from the source")
    args = cmd("file.import_midi", path=str(midi.resolve()))
    preview = json.loads(run(*args, "--inspect", "--compact").splitlines()[-1])
    plan_path = directory / "sound.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    samples = project.tracks[0].events[0]["tempo"] * preview["sample_rate"] / 1000000
    for t in preview["tracks"]:
        name = t["name"]
        target = plan["tracks"][name] if plan else {}
        params = target.get(
            "params", SYNTHS.get(name, dict(kick_decay=290, hat_decay=55, open_hat_decay=190))
        )
        plugin = "subtractive_synth" if name in SYNTHS else "drum_synth"
        args.extend(cmd("mix.instrument", track=t["id"], plugin=plugin, params=params))
        args.extend(cmd("mix.volume", tracks=[t["id"]], db=target.get("db", LEVELS[name])))
        for slot, fx in enumerate(target.get("fx", [])):
            args.extend(
                cmd(
                    "mix.insert", track=t["id"], slot=slot, plugin=fx["plugin"], params=fx["params"]
                )
            )
            for beat, value in fx.get("mix_beats", []):
                args.extend(
                    cmd(
                        "automation.set_point",
                        track=t["id"],
                        param=f"plugin:{chr(97 + slot)}:mix",
                        at=round(beat * samples),
                        value=value,
                    )
                )
    tempo = project.tracks[0].events[0]["tempo"]
    markers = [
        (e["text"], round(e["time"] * tempo * preview["sample_rate"] / (project.ppq * 1000000)))
        for e in project.tracks[0].events
        if e["type"] == "marker"
    ]
    if not preview["markers"]:
        for name, pos in markers:
            args.extend(cmd("markers.add", name=name, at=pos))
    # Long automation curves exceed the Windows command-line limit.
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        script = Path(temp) / "mix.txt"
        script.write_text(
            "\n".join(arg.replace("=", " ", 1) for arg in args[1::2]), encoding="utf8"
        )
        candidate = Path(temp) / "session.scraft"
        subprocess.check_output([cli, "script", script, "--save", candidate], encoding="utf8")
        if plan:
            verify(json.loads(candidate.read_text(encoding="utf8")), plan, samples)
        candidate.rename(out)
    saved = json.loads(run("--in", out, "--inspect"))
    if markers != [(m["name"], m["start"]) for m in saved["markers"]]:
        raise ValueError("Section markers changed")
    if abs(saved["tempo"][0]["bpm"] - 60000000 / tempo) > 0.001:
        raise ValueError("Tempo changed")
    for t, src in zip(saved["tracks"], project.tracks[1:], strict=True):
        (clip,) = t["clips"]
        data = run("--in", out, *cmd("midi.notes", clip=clip["id"]))
        notes = json.loads(data.split(": ", 1)[1])["notes"]
        observed = sorted((n["start"], n["length"], n["pitch"], n["velocity"]) for n in notes)
        expected = sorted(
            (n.start * 2, (n.end - n.start) * 2, n.pitch, n.velocity) for n in src.notes
        )
        instrument = "drum_synth" if src.role == "drums" else "subtractive_synth"
        if t["name"] != src.name or observed != expected or instrument != t["instrument"]:
            raise ValueError(f"Session mismatch: {src.name}")
        print(src.name, len(notes), "OK")
    print(len(markers), "markers OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--cli", type=Path, default=Path(r"D:\ArtCraft\SoundCraft\soundcraft-cli.exe"))
    export(**vars(p.parse_args()))
