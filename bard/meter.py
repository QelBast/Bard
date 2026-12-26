"""Measure SoundCraft stereo stems in aligned, non-overlapping ~85 ms blocks."""

import wave

import numpy as np

# Relative active block RMS in dB. These are adjustable mix preferences.
BALANCE = {
    "Kick": 0,
    "Snare": -3,
    "Hats": -10,
    "Percussion": -11,
    "Synth Bass": -2,
    "Arpeggio": -10,
    "Synth Stabs": -9,
    "Lead": -4,
    "Atmosphere": -12,
}


def db(power):
    return float(10 * np.log10(max(float(power), 1e-12)))


def measure(path):
    size = 4096
    window = np.hanning(size).astype("f")
    power = []
    low = []
    upper = []
    bands = np.zeros(5)
    energy = np.zeros(3)
    with wave.open(str(path)) as f:
        if f.getnchannels() != 2 or f.getsampwidth() != 2:
            raise ValueError("Expected stereo PCM16 stems")
        rate = f.getframerate()
        edges = np.searchsorted(np.fft.rfftfreq(size, 1 / rate), [0, 125, 250, 2000, 6500])
        while raw := f.readframes(size * 96):
            audio = np.frombuffer(raw, "<i2").astype("f").reshape(-1, 2) / 32768
            if len(audio) % size:
                audio = np.pad(audio, ((0, size - len(audio) % size), (0, 0)))
            x = audio.reshape(-1, size, 2)
            energy += np.array(
                [(x[:, :, 0] ** 2).sum(), (x[:, :, 1] ** 2).sum(), (x[:, :, 0] * x[:, :, 1]).sum()]
            )
            power.extend(np.mean(x * x, axis=(1, 2)))
            spectrum = np.abs(np.fft.rfft(x * window[None, :, None], axis=1)) ** 2
            b = (
                np.add.reduceat(spectrum.mean(axis=2), edges, axis=1)
                * 2
                / (size * (window**2).sum())
            )
            bands += b.sum(axis=0)
            low.extend(b[:, 0])
            upper.extend(b[:, 1])
    power = np.array(power)
    active = power[power > max(1e-9, power.max(initial=0) * 0.001)]
    p90 = np.percentile(active, 90) if len(active) else 0.0
    return (
        dict(
            active_db=round(db(p90), 3),
            crest_db=round(db(power.max(initial=0)) - db(p90), 3),
            fractions=(bands / max(1e-12, bands.sum())).round(5).tolist(),
            correlation=round(float(energy[2] / max(1e-12, np.sqrt(energy[0] * energy[1]))), 4),
            active_blocks=len(active),
        ),
        np.array(low),
        np.array(upper),
    )


def overlap(a, b):
    """Coincident energy as a proportion of the quieter low-frequency stem."""
    denom = min(float(a.sum()), float(b.sum()))
    return float(np.minimum(a, b).sum() / denom) if denom > 1e-8 else 0.0


def balance_for(names):
    if set(names) == set(BALANCE) | {"Countermelody", "Inner Voice"}:
        return {**BALANCE, "Countermelody": -8, "Inner Voice": -12}
    if set(names) != set(BALANCE):
        raise ValueError("Expected a nine or eleven track Bard project")
    return BALANCE


def analyze(files):
    balance = balance_for(files)
    data = {}
    lows = {}
    for name, path in files.items():
        data[name], lows[name], _ = measure(path)
    if not any(v["active_blocks"] for v in data.values()):
        raise ValueError("Missing stems or silent session")
    anchor = np.median(
        [data[k]["active_db"] - v for k, v in balance.items() if data[k]["active_blocks"]]
    )
    errors = {
        name: round(float(anchor + balance[name] - d["active_db"]), 3)
        for name, d in data.items()
        if d["active_blocks"]
    }
    return dict(
        stems=data,
        correction_db=errors,
        balance_mae_db=round(float(np.mean(np.abs(list(errors.values())))), 3),
        kick_bass_overlap=round(overlap(lows["Kick"], lows["Synth Bass"]), 4),
    )
