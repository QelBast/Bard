"""Exercise per-genre arrangement preferences and rebuilds using original Bard candidates."""

import json
import sys
import mido
from statistics import mean
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from bard.modern import GENRES, main


def run(root):
    root.mkdir(exist_ok=False, parents=True)

    def generate(genre, seed, name, extra):
        folder = root / genre / name
        sys.argv = [
            "bard.modern",
            str(folder),
            "--genre",
            genre,
            "--bars",
            "64",
            "--seed",
            str(seed),
            "--arranger",
            "runs/arrangement-v2-final.pt",
            "--motif",
            "runs/motif-v1.pt",
            "--sound",
            "auto",
            "--feel",
            "0.8",
            "--swing",
            "58",
            *extra,
        ]
        main()
        return json.loads((folder / "track.bard").read_text(encoding="utf8"))

    results = []
    for genre in GENRES:
        src = Path("runs/Learning23") / genre / "before"
        orig = json.loads((src / "track.bard").read_text(encoding="utf8"))
        orig["pinned"] = [1, 5, 8]
        pin = root / (genre + ".bard")
        pin.write_text(json.dumps(orig), encoding="utf8")
        profile = root / (genre + ".bardarr")
        profile.write_text(
            json.dumps(
                dict(
                    version=1,
                    strength=100,
                    examples=[
                        dict(
                            genre=genre,
                            track=3,
                            section="Chorus",
                            phase=i,
                            delta=[0, -0.5] + [0] * 18,
                        )
                        for i in range(4)
                    ],
                    sounds=[dict(genre=genre, track=6, instrument="bell")],
                )
            ),
            encoding="utf8",
        )
        values = []
        for name, extra in [("before", []), ("after", ["--arrangement-profile", str(profile)])]:
            project = generate(genre, 204, name, ["--pins", str(pin), *extra])
            folder = root / genre / name
            midi = mido.MidiFile(folder / "track.mid")
            source = mido.MidiFile(src / "track.mid")
            for i in orig["pinned"]:
                assert project["tracks"][i] == orig["tracks"][i]
                assert source.tracks[i] == midi.tracks[i]
            report = json.loads((folder / "arrangement.json").read_text(encoding="utf8"))
            chorus = {
                b
                for section in report["sections"]
                if section["name"] == "Chorus"
                for b in range(section["first_bar"] - 1, section["first_bar"] - 1 + section["bars"])
            }
            hats = project["tracks"][3]["notes"]
            values.append(
                round(mean(n["velocity"] for n in hats if n["start"] // 1920 in chorus), 2)
            )
            if extra:
                assert report["learned_sounds"] == {"6": "bell"}
                assert quiet == [n for n in hats if n["start"] // 1920 not in chorus]
            else:
                quiet = [n for n in hats if n["start"] // 1920 not in chorus]
        assert values[0] > values[1] + 20
        results.append(dict(genre=genre, chorus_velocity=values))
    (root / "results.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
