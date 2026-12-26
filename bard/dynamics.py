"""Phrase-level direction of a generated score before neural ranking."""

from dataclasses import replace

BAR = 1920


def shape(song, sections, mode, depth):
    """Leave the lead, harmony and bar positions intact. Trade supporting voices."""
    peaks = [s for s in sections if s["name"] in ("Chorus", "Drop")]
    peak = peaks[-1] if peaks else max(sections, key=lambda s: s["bars"])
    plan = []
    for i, s in enumerate(sections):
        name = s["name"]
        next_name = sections[i + 1]["name"] if i + 1 < len(sections) else ""
        for b in range(s["bars"]):
            bar = s["first_bar"] - 1 + b
            rise = (b + 1) / s["bars"]
            energy = {
                "Intro": 0.25 + 0.25 * rise,
                "Verse": 0.55,
                "Build": 0.50 + 0.40 * rise,
                "Breakdown": 0.30,
                "Outro": 0.56 - 0.34 * rise,
                "Chorus": 0.82,
                "Drop": 0.92,
            }.get(name, 0.6)
            if mode == "climb" and s["first_bar"] < peak["first_bar"]:
                energy *= 0.65 + 0.30 * bar / max(1, peak["first_bar"])
            if mode == "waves" and name in ("Chorus", "Drop", "Verse"):
                energy *= 0.73 if b % 8 < 4 else 1
            if s is peak and (mode != "waves" or b >= s["bars"] // 2):
                energy = 1
            transition = b == s["bars"] - 1 and next_name in ("Chorus", "Drop")
            plan.append(dict(energy=round(energy, 3), answer=b % 4 >= 2, transition=transition))
    tracks = []
    calls = {n.start // 480 for t in song.tracks if t.role == "lead" for n in t.notes}
    for t in song.tracks:
        if t.role in ("lead", "unknown") or not t.notes:
            tracks.append(t)
            continue
        notes = []
        for n in t.notes:
            bar, at = divmod(n.start, BAR)
            cue = plan[bar]
            e = cue["energy"]
            # Clear space before the downbeat and vary the call/response orchestration.
            if (
                cue["transition"]
                and at >= 1440
                and t.role in ("arp", "chords", "inner", "counter", "bass")
            ):
                continue
            if t.role in ("arp", "chords", "inner", "counter"):
                response = t.role in ("counter", "inner")
                if e < 0.45 and not response and at % 480:
                    continue
                if e < 0.99 and response and not cue["answer"] and n.start // 480 in calls:
                    continue
                if e < 0.85 and not response and cue["answer"] and at % 480:
                    continue
            gain = 1 + depth * (e - 0.72)
            if cue["transition"] and t.name in ("Snare", "Hats"):
                gain += 0.14 * at / BAR
            notes.append(replace(n, velocity=min(127, max(1, round(n.velocity * gain)))))
        tracks.append(replace(t, notes=notes))
    return replace(song, tracks=tracks), dict(
        mode=mode, depth=depth, peak_bar=peak["first_bar"], bars=plan
    )
