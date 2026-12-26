"""Render a single pre-fader stereo stem, using the same chain as live playback."""

import json
import sys
from pathlib import Path

import numpy as np

from .core import Project
from .live import BLOCK, Engine


def render(snapshot, output, key, settings):
    song = Project.load(snapshot)
    engine = Engine(song, {key: settings})
    engine.attach(snapshot)
    engine.seek(0)
    channel = engine.channels[key]
    end = round(song.tracks[0].end * engine.factor)
    with Path(output).open("xb") as stream:
        for frame in range(0, end, BLOCK):
            samples = channel.block(frame, min(BLOCK, end - frame), engine.rng[key], pre_fader=True)
            if not np.isfinite(samples).all():
                raise ValueError("Проверьте сигнал на выходе плагина.")
            stream.write(samples.T.astype("<f4", copy=False).tobytes())


if __name__ == "__main__":
    source, output, key, config = sys.argv[1:]
    render(source, output, key, json.loads(Path(config).read_text(encoding="utf8")))
