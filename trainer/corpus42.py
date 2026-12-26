"""Original synthetic 4/4 exercises. No external tracks or recordings."""

from pathlib import Path
from random import Random

from bard.core import Note, Project, Track
from bard.trap42 import KEYS


def build(folder, songs=96):
    for g, key in enumerate(KEYS):
        dest = folder / key
        dest.mkdir(parents=True, exist_ok=True)
        for s in range(songs):
            rng = Random(42000 + 1000 * g + s)
            parts = [
                Track(n, end=32 * 1920)
                for n in ("Kick", "Snare", "Hats", "Perc", "808 Bass", "Lead")
            ]
            root = rng.randrange(30, 40)
            walk = rng.choice([(0, 0, 8, 7), (0, 3, 0, 10), (0, 8, 5, 7), (0, 10, 8, 10)])
            for b in range(32):
                phase = b % 4
                strong = b % 16 >= 8
                base = root + walk[phase]
                if base > 42:
                    base -= 12

                def put(i, j, pitch, duration):
                    start = b * 1920 + j * 40
                    parts[i].notes.append(
                        Note(
                            start,
                            min(start + duration, (b + 1) * 1920),
                            pitch,
                            rng.randrange(83, 117),
                            9 if i < 4 else i - 4,
                        )
                    )

                kicks = list(((0, 15, 33), (0, 21), (0, 9, 18, 33), (0, 3, 15, 18, 30, 36))[g])
                if phase % 2:
                    kicks[-1] = [39, 30, 36, 42][g]
                if strong:
                    kicks.extend(((21,), (39,), (6, 42), (6, 33, 39))[g])
                if rng.random() < 0.55:
                    kicks.append(rng.choice((12, 27, 42, 45)))
                kicks = sorted(set(kicks))
                for j in kicks:
                    put(0, j, 36, 72)
                put(1, 24, 38, 75)
                if phase == 3 or (g == 3 and strong):
                    put(1, 45 if g != 3 else 12, 38, 72)
                hats = set(range(0, 48, 3 if strong and g in (2, 3) else 6))
                if g == 1:
                    hats.discard(12)
                if phase % 2 or strong:
                    t = rng.choice([6, 18, 36, 42])
                    hats.discard(t + 3)
                    hats.update((t + 2, t + 4))
                for j in hats:
                    put(2, j, 42, 48)
                for j in ((9, 42), (33,), (15, 39), (9, 27, 45))[g]:
                    put(3, j, 45, 90)
                low = [j for j in kicks if not j or j % 6 or rng.random() < 0.6]
                for j, end in zip(low, low[1:] + [48]):
                    put(
                        4,
                        j,
                        base + 12 * int(j >= 39 and phase == 3),
                        min(end - j, [24, 36, 10, 5][g]) * 40 - 12,
                    )
                calls = ((0, 3, 7, 10), (0, 7, 13), (0, 2, 5, 11, 14), (0, 1, 5, 6, 10, 12))
                answers = ((2, 5, 13, 15), (3, 10), (3, 6, 9, 12, 15), (0, 1, 4, 6, 7, 11, 14, 15))
                line = list((answers if phase % 2 else calls)[g])
                if not strong or rng.random() < 0.2:
                    line.pop(rng.randrange(len(line)))
                intervals = ((7, 3, 0, 10), (0, 1, 7, 3), (0, 7, 10, 3), (0, 0, 1, 0, 7, 6))[g]
                for u, j in enumerate(line):
                    off = (
                        intervals[(u + phase) % len(intervals)]
                        if rng.random() < 0.87
                        else rng.choice(intervals)
                    )
                    put(5, j * 3, base + 24 + off, 98)
            Project(480, parts).midi(dest / f"{s:03}.mid")


if __name__ == "__main__":
    build(Path("data/trap42"))
