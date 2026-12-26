"""Offline closed-loop mix for SoundCraft sessions exported by Bard."""

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from .core import Project
from .meter import analyze, balance_for


def command(name, **args):
    return name + " " + json.dumps(args, separators=(",", ":"))


def clamp(x, limit):
    return max(-limit, min(limit, x))


def duck_curve(ticks, ppq, rate, tempo, depth):
    unit = tempo * rate / (1e6 * ppq)
    times = sorted({round(t * unit) for t in ticks})
    recovery = round(min(0.19 * rate, 0.42 * ppq * unit))
    points = {0: 0}
    for i, t in enumerate(times):
        gap = times[i + 1] - t if i + 1 < len(times) else recovery + rate
        end = t + min(recovery, gap // 2)
        points[max(0, t - round(0.006 * rate))] = 0
        points[t] = -depth
        points[t + (end - t) // 5] = -depth
        points[end] = 0
    return sorted(points.items())


def gain_step(meter, target, ceiling):
    return round(min(target - meter["lufs"], ceiling - meter["true_peak_db"] - 0.15), 3)


def adjust(session, project, analysis, first):
    commands = []
    changes = {}
    for track in session["tracks"]:
        name = track["name"]
        info = analysis["stems"][name]
        if not info["active_blocks"]:
            continue
        tid = track["id"]
        mixer = track["mixer"]
        delta = round(clamp(analysis["correction_db"][name] * 0.7, 3 if first else 1.5), 2)
        change = changes[name] = {"delta_db": delta}
        commands.append(command("mix.volume", tracks=[tid], db=min(12, mixer["volume_db"] + delta)))
        if not first:
            continue

        def add(plugin, **params):
            slot = next(i for i, v in enumerate(mixer["inserts"]) if v is None)
            mixer["inserts"][slot] = plugin
            commands.append(
                command("mix.insert", track=tid, slot=slot, plugin=plugin, params=params)
            )
            change[plugin] = params
            return slot

        sub, body, _, _, air = info["fractions"]
        eq = {}
        if name not in ("Kick", "Synth Bass") and sub > 0.01:
            eq.update(hpf_on=1, hpf_freq=100 if name in ("Lead", "Atmosphere") else 140)
        if body > 0.24 and name not in ("Kick", "Synth Bass"):
            eq.update(low_mid_freq=210, low_mid_gain=-round(min(3, body * 5), 2))
        if air > 0.42:
            eq.update(high_shelf_gain=-round(air * 2, 2))
        if eq:
            add("eq_7band", **eq)
        if info["crest_db"] > 5 and name in ("Synth Bass", "Lead", "Synth Stabs", "Snare"):
            add(
                "compressor",
                threshold=round(max(-50, info["active_db"] + 1), 1),
                ratio=2,
                attack=14,
                release=95,
                mix=55,
            )
        if name in ("Arpeggio", "Synth Stabs", "Percussion", "Hats") and info["correlation"] > 0.75:
            pan = {"Arpeggio": -0.21, "Synth Stabs": 0.21, "Percussion": -0.12, "Hats": 0.12}[name]
            change["pan"] = pan
            for index, x in enumerate((pan - 0.68, pan + 0.68)):
                commands.append(command("mix.pan", tracks=[tid], index=index, pan=x))
        if name == "Synth Bass" and analysis["kick_bass_overlap"] > 0.08:
            slot = add("gain", gain=0)
            depth = round(min(4.5, analysis["kick_bass_overlap"] * 8), 2)
            ticks = [n.start for t in project.tracks if t.name == "Kick" for n in t.notes]
            curve = duck_curve(
                ticks,
                project.ppq,
                session["sample_rate"],
                project.tracks[0].events[0]["tempo"],
                depth,
            )
            for at, value in curve:
                commands.append(
                    command(
                        "automation.set_point",
                        track=tid,
                        param=f"plugin:{chr(97 + slot)}:gain",
                        at=at,
                        value=value,
                    )
                )
            change["duck"] = dict(depth_db=depth, points=len(curve))
    return commands, changes


def verify_session(initial, final, report):
    if any(initial[k] != final[k] for k in ("markers", "tempo", "sample_rate")):
        raise ValueError("Unexpected transport changes")
    for a, b in zip(initial["tracks"], final["tracks"], strict=True):
        if any(a[k] != b[k] for k in ("id", "name", "playlists", "instrument")):
            raise ValueError("Unexpected note or instrument change")
        if any(lane not in b["automation"] for lane in a["automation"]):
            raise ValueError("Original automation was lost")
        if report["passes"][0]["accepted"]:
            edits = report["passes"][0]["changes"].get(a["name"], {})
            if "duck" in edits:
                lanes = [lane for lane in b["automation"] if lane not in a["automation"]]
                if (
                    len(lanes) != 1
                    or not lanes[0]["enabled"]
                    or len(lanes[0]["points"]) != edits["duck"]["points"]
                ):
                    raise ValueError("Bass automation was lost")


def run_mix(source, out, cli, target=-18.0, ceiling=-1.5):
    if out.exists():
        raise FileExistsError(out)
    if not (-40 <= target <= -8 and -9 <= ceiling <= -0.3):
        raise ValueError("Expected -40..-8 LUFS and -9..-0.3 dBTP")
    original = source / "track.scraft"
    project = Project.load(source / "track.bard")

    def load(path):
        return json.loads(path.read_text(encoding="utf8"))

    initial = load(original)
    balance = balance_for([t["name"] for t in initial["tracks"]])
    if len(initial["tracks"]) != len(balance):
        raise ValueError("Duplicate track names")
    if any(
        t["mixer"]["automation_mode"] != "Read"
        or t["mixer"]["mute"]
        or t["mixer"]["solo"]
        or any(a["param"] == "Volume" for a in t["automation"])
        for t in initial["tracks"]
    ):
        raise ValueError("Use Read mode, no mutes or solos, and no volume automation")
    report = dict(target_lufs=target, ceiling_dbtp=ceiling, relative_db=balance, passes=[])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        tmp = Path(temp)

        def render(path, wav):
            text = subprocess.check_output(
                [cli, "run", "--in", path, "--bounce", wav], encoding="utf8"
            )
            metrics = json.loads(text.splitlines()[-1])
            if any(
                not isinstance(metrics[k], (int, float)) or not math.isfinite(metrics[k])
                for k in ("lufs", "true_peak_db")
            ):
                raise ValueError("Invalid or silent render")
            return {k: metrics[k] for k in ("lufs", "true_peak_db", "seconds")}

        def inspect(path):
            folder = tmp / "stems"
            text = subprocess.check_output(
                [
                    cli,
                    "run",
                    "--in",
                    path,
                    "--cmd",
                    "file.bounce_stems="
                    + json.dumps(dict(dir=str(folder.resolve()), bit_depth="16")),
                ],
                encoding="utf8",
            )
            paths = json.loads(text.split(": ", 1)[1])["files"]
            files = {Path(f).stem.split(" - ")[-1]: Path(f) for f in paths}
            stats = analyze(files)
            shutil.rmtree(folder)
            return stats

        def apply(path, commands, name):
            script = tmp / "commands.txt"
            script.write_text("\n".join(commands), encoding="utf8")
            dest = tmp / name
            subprocess.check_output(
                [cli, "script", script, "--in", path, "--save", dest], encoding="utf8"
            )
            return dest

        best = original
        report["before"] = render(best, tmp / "before.wav")
        stats = inspect(best)
        report["initial"] = stats
        print(
            "Before",
            report["before"],
            stats["balance_mae_db"],
            stats["kick_bass_overlap"],
            flush=True,
        )
        for i in range(2):
            commands, changes = adjust(load(best), project, stats, i == 0)
            candidate = apply(best, commands, f"balance{i}.scraft")
            measured = inspect(candidate)
            accept = measured["balance_mae_db"] < stats["balance_mae_db"]
            report["passes"].append(dict(changes=changes, measurement=measured, accepted=accept))
            print(
                "Balance",
                i,
                measured["balance_mae_db"],
                measured["kick_bass_overlap"],
                accept,
                flush=True,
            )
            if not accept:
                break
            best, stats = candidate, measured
        meter = render(best, tmp / "mix.wav")
        report["gain_passes"] = []
        for i in range(3):
            tracks = load(best)["tracks"]
            delta = min(
                gain_step(meter, target, ceiling), 12 - max(t["mixer"]["volume_db"] for t in tracks)
            )
            if abs(delta) < 0.05:
                break
            report["gain_passes"].append(dict(meter=meter, delta_db=delta))
            best = apply(
                best,
                [
                    command("mix.volume", tracks=[t["id"]], db=t["mixer"]["volume_db"] + delta)
                    for t in tracks
                ],
                f"level{i}.scraft",
            )
            meter = render(best, tmp / "mix.wav")
        if meter["true_peak_db"] > ceiling:
            raise ValueError("Cannot meet true peak ceiling")
        report["after"] = meter
        report["final_balance_mae_db"] = stats["balance_mae_db"]
        report["final_kick_bass_overlap"] = stats["kick_bass_overlap"]
        verify_session(initial, load(best), report)
        print("After", meter, flush=True)
        out.mkdir()
        for f in ("mix.wav", "before.wav"):
            shutil.copyfile(tmp / f, out / f)
        shutil.copyfile(best, out / "track.scraft")
        (out / "mix.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cli", type=Path, default=Path(r"D:\ArtCraft\SoundCraft\soundcraft-cli.exe"))
    p.add_argument("--target", type=float, default=-18)
    p.add_argument("--ceiling", type=float, default=-1.5)
    run_mix(**vars(p.parse_args()))
