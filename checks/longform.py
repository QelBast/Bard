"""Audit a saved long-form project's recurrence against its actual MIDI notes."""

import json
import sys
from pathlib import Path

from bard.core import read


def audit(root):
    report = json.loads((root / "form.json").read_text())
    project = read(root / "quartet.mid")
    assert len(project.bars()) == report["bars"] + 1
    assert all(a.end <= b.start for t in project.tracks for a, b in zip(t.notes, t.notes[1:]))
    assert max(n.end for t in project.tracks for n in t.notes) == 1920 * report["bars"]

    def clip(bar, part):
        origin = 1920 * (bar - 1)
        return [
            (n.start - origin, n.pitch)
            for n in project.tracks[part].notes
            if origin <= n.start < origin + 3840
        ]

    for s in report["sections"]:
        if not s.get("anchors"):
            continue
        first = s["motif_origin"]
        now = s["first_bar"]
        mode = s["mode"]
        source = clip(first, 1)
        part = 3 if mode == "echo" else 1
        if mode == "answer":
            source = [(2 * t, p) for t, p in source if t < 1920]
        played = clip(now, part)
        assert len(source) == len(played) > 0
        assert [x[0] for x in source] == [x[0] for x in played]
        shifts = {q - p for (_, p), (_, q) in zip(source, played)}
        if mode == "sequence":
            assert shifts in ({2}, {-2})
        elif mode == "echo":
            assert shifts == {-12}
        else:
            assert shifts == {0}
        changed = sum(clip(now, j) != clip(first, j) for j in range(1, 5) if j != part)
        print(first, now, mode, len(played), shifts, changed)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
