"""CUDA separation in Trainer. Export portable synchronized MIDI and .bard projects."""

import argparse
import json
import shutil
import sys
import wave
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bard.core import Note, Project, Track
from bard.transcribe43 import RATE, audio, percussion, pitched, tempo

from . import cache34

EXTENSIONS = {".wav", ".aif", ".aiff", ".flac", ".mp3"}
ROLES = ("drums", "bass", "other", "vocals")


@contextmanager
def canonical(source, work):
    # PCM16 inputs reuse the exact same cache keys as reference separation.
    if source.suffix.lower() == ".wav":
        try:
            with wave.open(str(source), "rb") as f:
                valid = f.getsampwidth() == 2 and 16000 <= f.getframerate() <= 192000
                if not 4 <= f.getnframes() / f.getframerate() <= 600 or f.getnchannels() > 2:
                    raise ValueError("Нужно 4–600 секунд, моно или стерео")
        except wave.Error:
            valid = False
        if valid:
            yield source
            return
    sys.path.insert(0, str(Path("runs/audio-libs").resolve()))
    try:
        from pedalboard.io import AudioFile
    finally:
        sys.path.pop(0)
    with TemporaryDirectory(dir=work) as tmp:
        path = Path(tmp) / "input.wav"
        with AudioFile(str(source)) as f, wave.open(str(path), "wb") as w:
            if not 4 <= f.frames / f.samplerate <= 600 or f.num_channels > 2:
                raise ValueError("Нужно 4–600 секунд, моно или стерео")
            w.setparams((f.num_channels, 2, 44100, 0, "NONE", ""))
            with f.resampled_to(44100) as stream:
                remaining = round(f.frames * 44100 / f.samplerate)
                while remaining:
                    chunk = stream.read(min(44100 * 5, remaining))
                    if not chunk.size:
                        break
                    if not np.isfinite(chunk).all():
                        raise ValueError("Некорректный сигнал")
                    w.writeframesraw((np.clip(chunk.T, -1, 1) * 32767).astype("<i2").tobytes())
                    remaining -= chunk.shape[1]
        yield path


def energy(path):
    total = count = 0
    with wave.open(str(path), "rb") as f:
        while block := f.readframes(44100):
            x = np.frombuffer(block, "<i2").astype("f")
            total += float(x @ x)
            count += len(x)
    return (total / max(1, count)) ** 0.5 / 32768


def attacks(notes, x, kicks):
    # Rearticulate a repeated bass pitch only if the separated bass also re-attacks.
    def level(a, b):
        samples = x[max(0, round(a * RATE)) : round(b * RATE)]
        return np.sqrt(np.mean(samples**2)) if samples.size else 0

    for start, end, pitch, velocity in sorted(notes):
        if pitch > 60:
            continue
        j = bisect_right(kicks, start)
        if j and start - kicks[j - 1] < 0.09 and level(kicks[j - 1], start + 0.03) > 0.025:
            start = kicks[j - 1]
        cuts = [start]
        for t in kicks[bisect_left(kicks, start + 0.11) : bisect_left(kicks, end - 0.07)]:
            if level(t + 0.025, t + 0.085) > max(0.035, 1.35 * level(t - 0.055, t - 0.005)):
                cuts.append(t)
        cuts.append(end)
        for a, b in zip(cuts, cuts[1:]):
            yield a, b, pitch, velocity


def assemble(source, folder, bpm=0, sensitivity=50):
    if (bpm and not 40 <= bpm <= 240) or not 0 <= sensitivity <= 100:
        raise ValueError("Проверьте BPM и чувствительность")
    x = audio(source)
    bpm = bpm or tempo(x)
    factor = bpm * 8
    length = round(len(x) * factor / RATE)
    del x
    end = max(4, (length + 1919) // 1920) * 1920
    parts = [
        Track(
            "Arrangement",
            end=end,
            events=[
                dict(type="set_tempo", time=0, tempo=round(60000000 / bpm)),
                dict(type="time_signature", time=0, numerator=4, denominator=4),
            ],
        )
    ]
    levels = {r: energy(folder / (r + ".wav")) for r in ROLES}
    peak = max(levels.values())
    skipped = []

    def events(role):
        if levels[role] < max(0.0001, peak * (0.045 if role == "vocals" else 0.012)):
            skipped.append(role)
            return []
        signal = audio(folder / (role + ".wav"))
        if role == "drums":
            return list(percussion(signal, sensitivity))
        threshold = 0.53 - 0.0036 * sensitivity
        seq = pitched(signal, threshold + (0.055 if role == "vocals" else 0))
        if role == "bass":
            return list(attacks(seq, signal, kicks))
        return list(seq)

    drums = events("drums")
    kicks = sorted(t for t, _, p, _ in drums if p == 36)
    bass = events("bass")
    other = events("other")
    vocals = events("vocals")

    def track(name, role, ch, notes, gm=0):
        # If two predictions for one pitch overlap, keep the later attack.
        result = []
        prev = {}
        for a, b, p, v in sorted(notes):
            start = max(0, round(a * factor))
            if start >= length:
                continue
            if p in prev:
                k = prev[p]
                n = result[k]
                if n.start == start:
                    continue
                if n.end > start:
                    result[k] = Note(n.start, start, p, n.velocity, ch)
            prev[p] = len(result)
            result.append(Note(start, min(length, max(start + 1, round(b * factor))), p, v, ch))
        if result:
            parts.append(
                Track(
                    name,
                    result,
                    []
                    if ch == 9
                    else [dict(type="program_change", time=0, channel=ch, program=gm)],
                    end,
                    role,
                )
            )

    for p, label in [(36, "Kick"), (38, "Snare"), (42, "Hi-Hat")]:
        track(label, "drums", 9, [n for n in drums if n[2] == p])
    track("Bass", "bass", 1, bass, 38)
    # Suppress identical onsets leaking into the accompaniment from the other stems.
    from collections import defaultdict

    anchors = defaultdict(list)
    for t, _, p, _ in sorted(bass + vocals):
        anchors[p].append(t)

    def duplicate(t, p):
        times = anchors[p]
        j = bisect_left(times, t - 0.06)
        return j < len(times) and times[j] <= t + 0.06

    track("Lead / Instruments", "lead", 0, [n for n in other if not duplicate(n[0], n[2])])
    track("Vocal melody", "counter", 2, vocals, 53)
    if len(parts) == 1:
        raise ValueError("Стемы не содержат распознаваемых нот")
    return Project(480, parts), dict(
        bpm=bpm, skipped=skipped, notes={t.name: len(t.notes) for t in parts[1:]}, rms=levels
    )


def export(song, folder):
    folder.mkdir(parents=True, exist_ok=False)
    song.save(folder / "track.bard")
    # Studio plays/exports bend curves itself. Keep wheel events only in MIDI.
    if any(e["type"] == "pitchwheel" for t in song.tracks for e in t.events):
        path = folder / "track.bard"
        data = json.loads(path.read_text(encoding="utf8"))
        for t in data["tracks"]:
            points = {}
            for e in t["events"]:
                if e["type"] != "pitchwheel":
                    continue
                tick = e["time"]
                if (
                    e["pitch"]
                    and tick > 0
                    and (not points or points[next(reversed(points))] == 0.5)
                ):
                    points.setdefault(tick - 1, 0.5)
                points[tick] = 0.5 + e["pitch"] / 16384
            if points:
                t["events"] = [e for e in t["events"] if e["type"] != "pitchwheel"]
                t["curves"] = {"bend39": [dict(tick=k, value=v) for k, v in sorted(points.items())]}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    song.midi(folder / "track.mid")
    for t in song.tracks[1:]:
        Project(480, [song.tracks[0], t]).midi(folder / (t.name.split()[0] + ".mid"))


def batch(dataset, out, bpm=0, sensitivity=50, limit=4096, days=30, keep=False, refine=False):
    import torch

    from .separate33 import SHA, network, separate

    if out.exists():
        raise FileExistsError(out)
    if not 1 <= limit <= 1048576 or not 1 <= days <= 3650:
        raise ValueError("Проверьте лимиты кэша")
    torch.set_num_threads(2)
    work = out.parent.resolve()
    work.mkdir(exist_ok=True, parents=True)
    root = work.parent / cache34.NAME
    files = [dataset] if dataset.is_file() else sorted(dataset.rglob("*"))
    files = [
        p
        for p in files
        if p.is_file()
        and not cache34.link(p)
        and p.suffix.lower() in EXTENSIONS
        and root not in p.resolve().parents
        and (work / "projects") not in p.resolve().parents
    ]
    if not files:
        raise ValueError("Нет аудиофайлов")
    model = None
    rows = []
    with cache34.locked(root):
        try:
            for i, path in enumerate(files, 1):
                rel = path.relative_to(dataset) if dataset.is_dir() else Path(path.name)
                dest = work / "projects" / rel
                row = dict(file=rel.as_posix())
                print(i, len(files), path.name, flush=True)
                try:
                    with canonical(path, work) as src:
                        digest = cache34.key(src, SHA)
                        with wave.open(str(src), "rb") as f:
                            size = round(f.getnframes() / f.getframerate() * 44100) * 16
                        extra = size * int(not (root / digest).exists())
                        cache34.cleanup(root, max(0, limit * 2**20 - extra), days, {digest})
                        if shutil.disk_usage(work).free < extra + size * int(keep) + 64 * 2**20:
                            raise OSError("Недостаточно места для стемов")

                        def produce(directory, source=src):
                            nonlocal model
                            if model is None:
                                model = network()
                            separate(model, source, directory)

                        folder, hit = cache34.obtain(root, digest, produce)
                        print("Стемы из кэша" if hit else "Стемы готовы", flush=True)
                        song, details = assemble(src, folder, bpm, sensitivity)
                        if refine:
                            from .refine45 import refine as improve

                            song = improve(song, folder, details)
                        export(song, dest)
                        if keep:
                            (dest / "stems").mkdir()
                            for name in cache34.FILES:
                                shutil.copyfile(folder / name, dest / "stems" / name)
                        row.update(
                            details,
                            project=(dest / "track.bard").relative_to(work).as_posix(),
                            cache_hit=hit,
                        )
                except (ValueError, RuntimeError, OSError, EOFError, wave.Error) as e:
                    row["error"] = str(e)
                rows.append(row)
                print(row, flush=True)
        finally:
            cache34.cleanup(root, limit * 2**20, days)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    if not any("project" in r for r in rows):
        raise ValueError("Не удалось распознать файлы. Проверьте отчёт.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bpm", type=int, default=0)
    parser.add_argument("--sensitivity", type=int, default=50)
    parser.add_argument("--cache-mib", type=int, default=4096)
    parser.add_argument("--cache-days", type=int, default=30)
    parser.add_argument("--keep-stems", action="store_true")
    parser.add_argument("--refine", action="store_true")
    a = parser.parse_args()
    batch(a.dataset, a.out, a.bpm, a.sensitivity, a.cache_mib, a.cache_days, a.keep_stems, a.refine)
