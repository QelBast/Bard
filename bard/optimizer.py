"""Live, bounded performance telemetry and a silent CPU calibration."""

import bisect
import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Prefetch:
    """One pending read, touching only the next two seconds of active stems."""

    def __enter__(self):
        self.worker = ThreadPoolExecutor(1)
        self.pending = None
        return self

    def __exit__(self, *args):
        self.worker.shutdown(wait=False, cancel_futures=True)

    def request(self, engine, source_rate):
        if self.pending and not self.pending.done():
            return
        arrays = [
            engine.channels[k].frozen
            for k in engine.enabled
            if engine.channels[k].frozen is not None
        ]
        if arrays:
            start = int(engine.frame * source_rate / engine.rate)
            self.pending = self.worker.submit(self.touch, arrays, start, source_rate)

    @staticmethod
    def touch(arrays, start, rate):
        # Every 512th stereo float frame touches a new 4 KiB page.
        for data in arrays:
            data[start : start + 2 * rate : 512, 0].copy()


class Forecaster:
    """Online nonlinear regression of render time as a fraction of the block budget."""

    def __init__(self):
        self.weights = [0.0] * 5
        self.mean = None

    def hidden(self, voices, attacks):
        return (
            1.0,
            math.tanh(voices / 3),
            math.tanh(attacks / 2),
            math.tanh((voices - attacks) / 4),
            math.tanh((voices + attacks - 4) / 3),
        )

    def predict(self, x):
        return sum(a * b for a, b in zip(self.weights, x, strict=True))

    def observe(self, elapsed, voices, attacks):
        elapsed = min(200.0, elapsed)
        if self.mean is None:
            self.mean = self.weights[0] = elapsed
        self.mean += 0.08 * (elapsed - self.mean)
        h = self.hidden(voices, attacks)
        rate = 0.12 * (elapsed - self.predict(h)) / sum(v * v for v in h)
        self.weights = [a + rate * v for a, v in zip(self.weights, h, strict=True)]

    def forecast(self, channel, start, length):
        def count(at):
            return bisect.bisect_left(channel.starts, at)

        peak = 0.0
        for offset in range(0, channel.rate * 2, length):
            a = start + offset
            hi = count(a + length)
            peak = max(
                peak, self.predict(self.hidden(hi - count(a - channel.lookback), hi - count(a)))
            )
        return round(max(self.mean or 0, min(peak, 200)), 3)


class Monitor:
    def __init__(self):
        self.model = Forecaster()
        self.plugins = {}
        self.times = {}
        self.warmup = 4

    def record(self, channel, start, length, elapsed):
        if self.warmup:
            self.warmup -= 1
            return
        if length < 256:
            return
        scale = 100 * channel.rate / length

        def count(t):
            return bisect.bisect_left(channel.starts, t)

        hi = count(start + length)
        self.model.observe(elapsed * scale, hi - count(start - channel.lookback), hi - count(start))
        for name, seconds in self.times.items():
            value = seconds * scale
            self.plugins[name] = 0.92 * self.plugins.get(name, value) + 0.08 * value

    def snapshot(self, c, start, length):
        return dict(
            load=round(self.model.mean or 0, 3),
            forecast=self.model.forecast(c, start, length),
            plugins={k: round(v, 3) for k, v in self.plugins.items() if k in c.plugins},
            frozen=c.frozen is not None,
        )


def benchmark():
    from .core import Note, Project, Track
    from .live import BLOCK, RATE, Engine

    end = 1920 * 16
    song = Project(
        480, [Track("Tempo", events=[dict(time=0, type="set_tempo", tempo=500000)], end=end)]
    )
    for i in range(11):
        song.tracks.append(
            Track("Bench", [Note(t, t + 440, 48 + i, 85) for t in range(0, end, 480)], role="lead")
        )
    engine = Engine(
        song, {str(i): dict(level=70, pan=0, echo=10, compression=25, low=1) for i in range(1, 12)}
    )
    engine.seek(0)
    samples = []
    for i in range(100):
        begin = time.perf_counter()
        engine.pull(BLOCK)
        if i >= 10:
            samples.append((time.perf_counter() - begin) * RATE * 100 / BLOCK)
    return dict(median=round(statistics.median(samples), 2), p95=round(sorted(samples)[85], 2))


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(benchmark()))
