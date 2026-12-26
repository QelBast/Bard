"""Offline, reference-guided stereo mastering for rendered Bard mixes."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .master_meter import RATE, analyze, db, decode, meter, save

EDGES = (125, 350, 2000, 6500)


def profile(files):
    records = {str(p): analyze(decode(p)) for p in files}
    if not records:
        raise ValueError("Supply at least one audio reference")
    medians = {
        k: np.median([r[k] for r in records.values()], axis=0).tolist()
        for k in ("lufs", "plr_db", "lra_lu", "bands_db")
    }
    return dict(files=records, median=medians)


def split(x):
    # Complementary zero-phase crossovers: at unity the five bands sum to x.
    prev = 0
    for freq in EDGES:
        sos = signal.butter(2, freq, fs=RATE, output="sos")
        low = signal.sosfiltfilt(sos, x, axis=1).astype("f")
        yield low - prev
        prev = low
    yield x - prev


def envelope(band, strength):
    # Stereo-linked 10 ms RMS, with a short lookahead and slower release.
    hop = RATE // 100
    padded = np.pad(band, ((0, 0), (0, -band.shape[1] % hop)))
    power = (padded.reshape(2, -1, hop) ** 2).mean((0, 2))
    active = power[power > max(1e-9, power.max() * 0.001)]
    if not len(active):
        return 0.0, 0.0
    threshold = np.percentile(active, 82)
    over = 10 * np.log10(np.maximum(power / threshold, 1))
    reduce = np.minimum(over * strength, 2.5)
    for i in range(1, len(reduce)):
        reduce[i] = max(reduce[i], reduce[i - 1] * 0.92)
    smooth = ndimage.gaussian_filter1d(reduce, 1.15)
    curve = np.interp(np.arange(band.shape[1]), np.arange(len(reduce)) * hop, smooth).astype("f")
    return curve, float(smooth.max())


def tone(x, source, ref):
    diff = np.asarray(ref["bands_db"]) - source["bands_db"]
    eq = np.clip((diff - np.median(diff)) * 0.32, -1.5, 1.5)
    y = np.zeros_like(x)
    settings = []
    for i, band in enumerate(split(x)):
        reduction, peak = envelope(band, (0.33, 0.27, 0.2, 0.2, 0.18)[i])
        y += band * 10 ** ((float(eq[i]) - reduction) / 20)
        settings.append(dict(eq_db=round(float(eq[i]), 3), max_compression_db=round(peak, 3)))
    return y, settings


def peak_frames(x):
    # Fourfold interpolation with overlap to avoid filter resets at chunk edges.
    hop = RATE // 1000
    result = []
    for start in range(0, x.shape[1], RATE * 4):
        end = min(start + RATE * 4, x.shape[1])
        left = max(0, start - 32)
        samples = signal.resample_poly(x[:, left : end + 32], 4, 1, axis=1, window=("kaiser", 8.6))
        peaks = np.abs(samples[:, 4 * (start - left) : 4 * (end - left)]).max(axis=0)
        result.append(np.pad(peaks, (0, -len(peaks) % (4 * hop))).reshape(-1, 4 * hop).max(1))
    return np.concatenate(result)


def limit(x, peaks, gain, ceiling):
    required = np.maximum(0, 20 * np.log10(np.maximum(peaks, 1e-10)) + gain - ceiling + 0.36)
    # A shared gain curve protects stereo imaging. Hold through each peak,
    # anticipate by up to 3 ms, then decay with an 80 ms release constant.
    held = ndimage.maximum_filter1d(required, size=5, mode="nearest")
    for i in range(1, len(held)):
        held[i] = max(held[i], held[i - 1] * 0.98758)
    smooth = ndimage.uniform_filter1d(held, size=3, mode="nearest")
    hop = RATE // 1000
    positions = np.arange(len(smooth)) * hop
    gain_curve = 10 ** ((gain - smooth) / 20)
    out = np.empty_like(x)
    for start in range(0, x.shape[1], RATE):
        stop = min(start + RATE, x.shape[1])
        out[:, start:stop] = x[:, start:stop] * np.interp(
            np.arange(start, stop), positions, gain_curve
        )
    return out, dict(
        gain_db=round(gain, 3),
        max_reduction_db=round(float(smooth.max()), 3),
        over_1db_percent=round(float((smooth > 1).mean() * 100), 3),
    )


def acceptable(before, after, limiter, ceiling):
    return (
        after["true_peak_db"] <= ceiling
        and after["plr_db"] >= min(11, before["plr_db"]) - 0.1
        and after["lra_lu"] >= before["lra_lu"] - 1.5
        and limiter["max_reduction_db"] <= 5
        and limiter["over_1db_percent"] <= 20
    )


def master(source, out, files, ceiling=-1.0, target=None):
    if out.exists():
        raise FileExistsError(out)
    if not -6 <= ceiling <= -0.3 or (target is not None and not -30 <= target <= -8):
        raise ValueError("Use a ceiling from -6 to -0.3 and target from -30 to -8")
    refs = profile(files)
    ref = refs["median"]
    x = decode(source)
    before = analyze(x)
    goal = float(np.clip(ref["lufs"], -18, -10)) if target is None else target
    goal = round(goal, 3)
    proposed = min(goal, ceiling - max(11, ref["plr_db"]))
    report = dict(
        source=str(source),
        before=before,
        references=refs,
        ceiling_dbtp=ceiling,
        goal_lufs=goal,
        initial_target_lufs=proposed,
        attempts=[],
    )
    y, report["bands"] = tone(x, before, ref)
    base = meter(y)
    peaks = peak_frames(y)
    gain = min(proposed - base["lufs"], ceiling - db(peaks.max()) + 4.6)
    print(source, before["lufs"], "target", goal, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "master.wav"
        wet = 1.0
        for attempt in range(5):
            if attempt == 2 and report["attempts"][-1]["meter"]["lra_lu"] < before["lra_lu"] - 1.5:
                # Back off compression before abandoning multiband processing.
                wet = 0.5
                y = (x + y) * wet
                peaks = peak_frames(y)
            if attempt == 4:
                wet = 0.0
                # Fail safe: keep original dynamics, only adjust the global gain.
                gain = min(
                    goal - before["lufs"],
                    ceiling - max(before["true_peak_db"], db(peak_frames(x).max())) - 0.2,
                )
                z = x * 10 ** (gain / 20)
                stats = dict(gain_db=gain, max_reduction_db=0, over_1db_percent=0)
            else:
                z, stats = limit(y, peaks, gain, ceiling)
            save(path, z)
            del z
            rendered = decode(path)
            if rendered.shape != x.shape:
                raise ValueError("Render length mismatch")
            result = analyze(rendered)
            independent = round(db(peak_frames(rendered).max()), 3)
            del rendered
            ok = (
                acceptable(before, result, stats, ceiling)
                and independent <= ceiling
                and result["mono_loss_db"] >= before["mono_loss_db"] - 0.5
                and result["lufs"] <= goal + 0.25
            )
            report["attempts"].append(
                dict(limiter=stats, meter=result, peak_4x_db=independent, accepted=ok, wet=wet)
            )
            print(result, "4x", independent, ok, flush=True)
            if ok:
                report.update(after=result, mode="gain_only" if attempt == 4 else "multiband")
                out.mkdir()
                path.rename(out / "master.wav")
                (out / "master.json").write_text(json.dumps(report, indent=2, allow_nan=False))
                return report
            excess = max(independent, result["true_peak_db"]) - ceiling
            gain -= max(1.0, result["lufs"] - goal + 0.1, excess + 0.2)
            if excess > 0:
                ceiling -= excess + 0.1
    raise ValueError("No master passed dynamic and peak limits")


def preview(source, out, start, seconds):
    """Attenuate the louder excerpt to match the quieter one in integrated LUFS."""
    paths = [out / "A.wav", out / "B.wav"]
    if any(p.exists() for p in paths):
        raise FileExistsError("Preview already exists")
    if start < 0 or seconds < 3:
        raise ValueError("Expected a nonnegative offset and at least three seconds")
    span = slice(round(start * RATE), round((start + seconds) * RATE))
    clips = [decode(p)[:, span].copy() for p in [source, out / "master.wav"]]
    if clips[0].shape != clips[1].shape:
        raise ValueError("Mismatched sources")
    levels = [meter(clip)["lufs"] for clip in clips]
    for path, clip, level in zip(paths, clips, levels):
        save(path, clip * 10 ** ((min(levels) - level) / 20))
    return [meter(decode(p))["lufs"] for p in paths]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ref", type=Path, action="append")
    p.add_argument("--ceiling", type=float, default=-1.0)
    p.add_argument("--target", type=float)
    p.add_argument("--preview", nargs=2, type=float, metavar=("START", "SECONDS"))
    a = p.parse_args()
    master(a.source, a.out, a.ref or sorted(Path("data/refs").glob("*.mp4")), a.ceiling, a.target)
    if a.preview:
        print("A/B LUFS", preview(a.source, a.out, *a.preview))
