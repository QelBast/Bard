"""Rule-based SoundCraft timbres and beat-synchronous insert automation."""

from copy import deepcopy
from math import isclose

PALETTES = ("auto", "warm", "bright", "dark")


def design(project, report, palette, synths, levels):
    settings = report["settings"]
    bpm = settings["bpm"]
    quarter = 60000 / bpm
    lead = next(t for t in project.tracks if t.role == "lead")
    bars = sum(s["bars"] for s in report["sections"] if s["name"] in ("Verse", "Chorus", "Drop"))
    busy = len(lead.notes) / max(1, bars) > 6
    if palette == "auto":
        palette = (
            "dark"
            if settings.get("scale") == "phrygian"
            else ("bright" if settings["style"] == "breaks" or bpm >= 135 else "warm")
        )
    cutoff, wave, detune, space = {
        "warm": (0.8, 1, 7, 1.15),
        "bright": (1.35, 3, 4, 0.85),
        "dark": (0.58, 2, 11, 1.3),
    }[palette]
    tracks = {}
    for name, db in levels.items():
        if not any(t.name == name for t in project.tracks):
            continue
        params = deepcopy(synths.get(name))
        if params:
            params.update(cutoff=round(params["cutoff"] * cutoff), velocity=85)
            if name == "Lead":
                params.update(
                    osc1_wave=wave,
                    osc2_detune=detune,
                    amp_release=60 if busy else 125,
                    amp_attack=4 if busy else 10,
                    filter_env_amount=37,
                )
            elif name == "Synth Bass":
                params.update(
                    osc_mix=16 if busy else 26, amp_release=round(quarter * 0.09), resonance=12
                )
            elif name == "Arpeggio":
                params.update(amp_decay=round(quarter * 0.2), osc2_detune=-detune)
            elif name == "Atmosphere":
                params.update(
                    osc2_detune=detune + 5,
                    amp_attack=round(quarter * 0.47),
                    amp_release=round(quarter * 0.86),
                )
            else:
                params.update(amp_decay=round(quarter * 0.24), osc1_wave=wave)
        else:
            params = dict(
                kick_decay=round(quarter * 0.60),
                hat_decay=round(quarter * 0.11),
                open_hat_decay=round(quarter * 0.40),
                snare_snappy=75 if settings["style"] == "breaks" else 52,
            )
        tracks[name] = dict(params=params, db=db, fx=[])

    def insert(name, plugin, **params):
        tracks[name]["fx"].append(dict(plugin=plugin, params=params))

    if "Countermelody" in tracks:
        insert("Countermelody", "room_reverb", decay=0.9, mix=14, low_cut=240)
    insert("Synth Bass", "saturator", drive=2, mix=18, output=-1)
    insert("Snare", "room_reverb", decay=0.54, mix=9, low_cut=220)
    insert("Synth Stabs", "room_reverb", decay=0.75, mix=12, low_cut=230)
    insert("Arpeggio", "mod_delay", time=round(quarter * 0.75, 2), mix=11, feedback=18, lpf=6200)
    insert(
        "Lead",
        "mod_delay",
        time=round(quarter * (0.5 if busy else 0.75), 2),
        mix=10,
        feedback=17,
        lpf=5100,
    )
    insert("Lead", "plate_reverb", decay=round(1.2 * space, 2), low_cut=260, mix=10, pre_delay=24)
    insert("Atmosphere", "chorus", depth=29, mix=24, rate=0.35)
    insert("Atmosphere", "plate_reverb", decay=round(2.2 * space, 2), low_cut=280, mix=22)
    for name, slot, base in [
        ("Lead", 0, 9 if busy else 13),
        ("Atmosphere", 1, 21),
        ("Arpeggio", 0, 10),
    ]:
        points = []
        for s in report["sections"]:
            first = (s["first_bar"] - 1) * 4
            stop = first + s["bars"] * 4
            initial, final = {
                "Intro": (1.35, 1.0),
                "Build": (0.85, 1.75),
                "Drop": (0.55, 0.8),
                "Breakdown": (1.45, 1.15),
                "Outro": (1.0, 1.65),
            }.get(s["name"], (1.0, 1.1))
            points.extend([[first, round(base * initial)], [stop - 1, round(base * final)]])
        tracks[name]["fx"][slot]["mix_beats"] = points
    return dict(palette=palette, busy_lead=busy, tracks=tracks)


def verify(saved, plan, samples):
    def check(actual, expected):
        for key, value in expected.items():
            if not isclose(actual[key], value, abs_tol=0.001):
                raise ValueError(f"SoundCraft changed {key}: {actual[key]} vs {value}")

    for t in saved["tracks"]:
        target = plan["tracks"][t["name"]]
        check(t["instrument"]["params"], target["params"])
        check(t["mixer"], {"volume_db": target["db"]})
        for slot, fx in enumerate(target["fx"]):
            effect = t["mixer"]["inserts"][slot]
            if effect["plugin"] != fx["plugin"] or effect["bypass"] or not effect["active"]:
                raise ValueError(f"Inactive or wrong effect on {t['name']}")
            check(effect["params"], fx["params"])
            if "mix_beats" in fx:
                param = {"Plugin": {"slot": slot, "param": "mix"}}
                lane = next(a for a in t["automation"] if a["param"] == param and a["enabled"])
                expected = [(round(beat * samples), value) for beat, value in fx["mix_beats"]]
                if (
                    expected != [(p["at"], p["value"]) for p in lane["points"]]
                    or t["mixer"]["automation_mode"] != "Read"
                ):
                    raise ValueError("Automation mismatch")
