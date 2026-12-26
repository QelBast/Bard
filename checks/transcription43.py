import json
from pathlib import Path

from bard.core import read_midi
from bard.transcribe43 import convert


def benchmark(root):
    totals = {True: [0, 0, 0], False: [0, 0, 0]}
    for k in ["trap", "dark-trap", "hard-trap", "trap-metal"]:
        folder = root / k
        song = convert(folder / "clip.wav")
        song.midi(folder / "recognized.mid")
        song.save(folder / "recognized.bard")
        src = read_midi(folder / "clip.mid")
        bpm = round(60000000 / song.tracks[0].events[0]["tempo"])
        assert (
            bpm
            == json.loads((folder / "arrangement.json").read_text(encoding="utf8"))["settings"][
                "bpm"
            ]
        )
        print(root, k, bpm, end=" ")
        for drum in (True, False):

            def notes(project):
                return sorted(
                    (n.start, n.pitch)
                    for t in project.tracks
                    for n in t.notes
                    if (n.channel == 9) == drum and (not drum or n.pitch in [36, 38, 42])
                )

            pred = notes(song)
            target = notes(src)
            n = len(pred)
            for start, pitch in target:
                nearby = [
                    j
                    for j, (a, p) in enumerate(pred)
                    if p == pitch and abs(start - a) <= bpm * 480 / 60 * 0.05
                ]
                if nearby:
                    pred.pop(min(nearby, key=lambda j: abs(start - pred[j][0])))
            hits = n - len(pred)
            print((hits, n, len(target)), end=" ")
            for i, v in enumerate([hits, n, len(target)]):
                totals[drum][i] += v
        print()
    for key, (h, n, t) in totals.items():
        print("drums" if key else "pitched", h, n, t, round(2 * h / (n + t), 4))


if __name__ == "__main__":
    benchmark(Path("runs/audio43"))
