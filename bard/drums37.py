"""Layered dry electronic percussion, rendered once into project samples."""

import numpy as np


def hit(key, i, seed, kit, extras=None):
    extras = extras if kit == "auto" and extras else []
    hard = kit == "impact" or (
        kit == "auto"
        and key in ("brostep", "riddim-dubstep", "brazilian-phonk", "hard-trap", "trap-metal")
    )
    rng = np.random.default_rng((seed + 370 + i) % 2**32)
    t = np.arange(round(44100 * (0.51, 0.39, 0.16, 0.235)[i])) / 44100
    n = rng.normal(size=t.size)
    tau = 2 * np.pi

    def noise(lo, hi):
        f = np.fft.rfftfreq(len(t), 1 / 44100)
        x = np.fft.irfft(np.fft.rfft(n) * ((f >= lo) & (f <= hi)), len(t))
        return x / max(x.std(), 1e-8)

    def tone(hz, drop, speed):
        return np.sin(tau * (hz * t + drop / speed * (1 - np.exp(-speed * t))))

    if i == 0:
        fundamental = {
            "brostep": 52,
            "hard-trap": 55,
            "trap-metal": 62,
            "dark-trap": 43,
            "riddim-dubstep": 49,
            "brazilian-phonk": 58,
            "melodic-dubstep": 54,
        }.get(key, 47)
        body = tone(fundamental, 166, 52) * np.exp(-t * (10 if hard else 8))
        punch = tone(94, 460, 190) * np.exp(-t * 57)
        click = noise(2200, 9200) * np.exp(-t * 430)
        x = np.tanh((2.3 if hard else 1.55) * body + 0.86 * punch + 0.32 * click)
    elif i == 1:
        shell = tone(189 if hard else 214, 115, 99) * np.exp(-t * 16) + 0.36 * tone(
            338, 66, 80
        ) * np.exp(-t * 24)
        clap = sum(np.exp(-np.maximum(t - d, 0) * 210) * (t >= d) for d in [0, 0.009, 0.017, 0.026])
        x = np.tanh(
            shell * (0.78 if 39 in extras else 1.65)
            + noise(850, 6500) * ((0.95 if 39 in extras else 0.39) * clap + 0.36 * np.exp(-t * 13))
            + noise(5200, 14000) * 0.27 * np.exp(-t * 24)
        )
    elif i == 2:
        ring = sum(np.sin(tau * f * t) for f in [5213, 6543, 8061, 9707, 11231])
        x = np.tanh(
            (0.25 * ring + 0.72 * noise(6800, 15900))
            * np.exp(-t * (25 if 46 in extras else 49 if hard else 35))
        )
    elif 37 in extras:
        x = np.tanh(
            (tone(524, 110, 95) + 0.62 * tone(913, 155, 135) + 0.52 * noise(1900, 6900))
            * np.exp(-t * 58)
        )
    elif kit == "auto" and key == "trap-metal":
        x = np.tanh((noise(3400, 15300) + 0.7 * tone(319, 0, 1)) * np.exp(-t * 13))
    elif kit == "auto" and key in ("trap", "dark-trap", "hard-trap"):
        # Breathier open hat between the closed rolls.
        x = noise(6300, 15500) * np.exp(-t * 17)
    elif kit == "auto" and key == "brazilian-phonk":
        x = np.tanh((tone(543, 0, 1) + 0.7 * tone(845, 0, 1)) * 2) * np.exp(-t * 18)
    elif kit == "auto" and key in ("dubstep", "brostep", "riddim-dubstep"):
        # Short rim, without the falling tom pitch over the bass.
        hz = {"dubstep": 376, "brostep": 824, "riddim-dubstep": 587}[key]
        x = (tone(hz, 0, 1) + 0.65 * noise(1500, 8300)) * np.exp(-t * 54)
    else:
        x = np.tanh(
            (tone(475, 270, 62) + 0.52 * tone(743, 350, 84) + 0.32 * noise(2400, 8400))
            * np.exp(-t * 26)
        )
    return x * np.minimum(1, t * 4900)
