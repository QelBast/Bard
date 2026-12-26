from pathlib import Path

from bard.core import read_midi


def counts(source, output, drum, bpm):
    def notes(song):
        return sorted(
            (n.start, n.pitch)
            for t in song.tracks
            for n in t.notes
            if (n.channel == 9) == drum and (not drum or n.pitch in (36, 38, 42))
        )

    ref = notes(source)
    pred = notes(output)
    n = len(pred)
    for a, h in ref:
        near = [j for j, (t, p) in enumerate(pred) if h == p and abs(t - a) <= bpm * 0.4]
        if near:
            pred.pop(min(near, key=lambda j: abs(a - pred[j][0])))
    return n - len(pred), n, len(ref)


def compare(folder):
    for drum in (True, False):
        for version in ("4.4", "4.5"):
            rows = []
            for name in ("trap", "dark-trap", "hard-trap", "trap-metal"):
                p = Path("runs/audio43") / name
                src = read_midi(p / "clip.mid")
                song = read_midi(
                    Path("runs/audio44") / name / "44.mid"
                    if version == "4.4"
                    else folder / (name + ".wav") / "track.mid"
                )

                def speed(project):
                    return round(
                        60000000
                        / next(
                            e["tempo"]
                            for t in project.tracks
                            for e in t.events
                            if e["type"] == "set_tempo"
                        )
                    )

                assert speed(src) == speed(song)
                rows.append(counts(src, song, drum, speed(src)))
            h, n, t = map(sum, zip(*rows))
            print("drums" if drum else "pitched", version, rows, "F1", round(2 * h / (n + t), 4))


if __name__ == "__main__":
    import sys

    compare(Path(sys.argv[1]))
