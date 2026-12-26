"""Write a local diagnostic fixture with two simultaneous isolated MIDI probes."""

import json
import sys
from pathlib import Path

from soundcraft import fixture

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=False)
(root / "probe.mid").write_bytes(fixture())
entry = dict(
    path="probe.mid",
    work_id="probe-a",
    source="checks/soundcraft.py",
    license="synthetic test only",
    approved=True,
    profiles=["research"],
    roles={"1": "bass", "2": "lead"},
    split="train",
)
(root / "manifest.json").write_text(json.dumps([entry], indent=2), encoding="utf8")
