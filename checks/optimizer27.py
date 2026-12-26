"""Measure CPU overhead of channel and plug-in profiling without a sound device."""

import json
import sys
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from bard.core import Project
from bard.live import BLOCK, RATE, Engine
from bard.optimizer import Monitor

song = Project.load(sys.argv[1])
config = {
    str(i): dict(level=80, pan=0, echo=10, low=-2, mid=2, high=3, compression=50)
    for i in range(1, 12)
}
elapsed = [[], []]
for trial in range(6):
    outputs = []
    for enabled in (0, 1):
        engine = Engine(song, config)
        if enabled:
            for channel in engine.channels.values():
                channel.monitor = Monitor()
        engine.seek(20 * 1920)
        blocks = []
        start = process_time()
        for n in range(360):
            blocks.append(engine.pull(BLOCK))
            if enabled and n % 22 == 21:
                json.dumps(
                    {
                        k: c.monitor.snapshot(c, engine.frame, BLOCK)
                        for k, c in engine.channels.items()
                    }
                )
        cpu = process_time() - start
        if trial:
            elapsed[enabled].append(cpu * 1000 * RATE / (360 * BLOCK))
        outputs.append(np.concatenate(blocks))
    np.testing.assert_array_equal(*outputs)
result = dict(
    ms_per_audio_second_without=median(elapsed[0]), ms_per_audio_second_with=median(elapsed[1])
)
print(result)
Path("runs/optimizer27.json").write_text(json.dumps(result, indent=2))
