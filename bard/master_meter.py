"""Offline EBU R128 and stereo spectral analysis at 48 kHz."""

import wave

import av
import numpy as np

RATE = 48000


def decode(path):
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"No audio in {path}")
        chunks = [y.to_ndarray() for x in container.decode(audio=0) for y in resampler.resample(x)]
        chunks.extend(y.to_ndarray() for y in resampler.resample(None))
    if not chunks:
        raise ValueError(f"Empty audio in {path}")
    return np.concatenate(chunks, axis=1)


def save(path, x):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 3, RATE, 0, "NONE", "not compressed"))
        for i in range(0, x.shape[1], RATE):
            pcm = np.rint(x[:, i : i + RATE].T.astype(np.float64) * 8388608)
            if not np.isfinite(pcm).all() or pcm.max() > 8388607 or pcm.min() < -8388608:
                raise ValueError("PCM24 overload")
            data = np.ascontiguousarray(pcm, dtype="<i4").view("u1").reshape(-1, 4)
            f.writeframesraw(data[:, :3].tobytes())


def db(x):
    return float(20 * np.log10(max(float(x), 1e-10)))


def meter(x):
    if x.shape[0] != 2 or x.shape[1] < RATE * 3 or not np.isfinite(x).all():
        raise ValueError("Expected at least three seconds of finite stereo audio")
    graph = av.filter.Graph()
    src = graph.add_abuffer(sample_rate=RATE, format="fltp", layout="stereo")
    sink = graph.add("abuffersink")
    graph.link_nodes(src, graph.add("ebur128", "metadata=1:peak=true"), sink)
    graph.configure()
    block = RATE // 10
    peak = 0.0
    # Pad the last partial meter frame only, never the output audio.
    for start in range(0, x.shape[1], RATE):
        part = x[:, start : start + RATE]
        if part.shape[1] % block:
            part = np.pad(part, ((0, 0), (0, -part.shape[1] % block)))
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(part, dtype="f"), format="fltp", layout="stereo"
        )
        frame.sample_rate = RATE
        frame.pts = start
        src.push(frame)
        while True:
            try:
                meta = sink.pull().metadata
                peak = max(peak, float(meta["lavfi.r128.true_peak"]))
            except BlockingIOError:
                break
    loudness = float(meta["lavfi.r128.I"])
    if loudness <= -69.99 or not peak:
        raise ValueError("Silent or below loudness gate")
    tp = db(peak)
    return dict(
        lufs=loudness,
        lra_lu=float(meta["lavfi.r128.LRA"]),
        true_peak_db=round(tp, 3),
        plr_db=round(tp - loudness, 3),
    )


def spectrum(x):
    # Equal channel weighting, including out-of-phase material.
    power = np.zeros(5)
    size = 4096
    window = np.hanning(size).astype("f")
    edges = np.searchsorted(np.fft.rfftfreq(size, 1 / RATE), [0, 125, 350, 2000, 6500])
    for i in range(0, x.shape[1] - size + 1, size * 128):
        y = x[:, i : i + size * 128]
        spec = (
            np.abs(np.fft.rfft(y[:, : y.shape[1] // size * size].reshape(-1, size) * window)) ** 2
        )
        power += np.add.reduceat(spec.sum(0), edges)
    left, right = x
    aa, bb, c = [float(v) for v in (left @ left, right @ right, left @ right)]
    return dict(
        bands_db=[round(db(v) / 2, 3) for v in power / max(power.sum(), 1e-20)],
        correlation=round(c / max(1e-20, (aa * bb) ** 0.5), 4),
        mono_loss_db=round(db((aa + bb + 2 * c) / max(1e-20, 2 * (aa + bb))) / 2, 3),
    )


def analyze(x):
    return dict(seconds=round(x.shape[1] / RATE, 4), **meter(x), **spectrum(x))
