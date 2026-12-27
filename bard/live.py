"""Studio audio worker. Only the explicit runtime routing message may select native plugins."""

import base64
import bisect
import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import (
    designer53,
    expression39,
    lab54,
    punch50,
    realism55,
    resynth37,
    synth35,
    synth38,
    timbre52,
)
from .bass import VOICES, synth
from .preview import RATE, voice

sys.path.insert(0, str(Path("runs/audio-libs").resolve()))
BLOCK = 1024


def load(path, name=None):
    from pedalboard import load_plugin

    if Path(path).suffix.lower() != ".vst3":
        raise ValueError("Нужен файл VST3.")
    return load_plugin(path, plugin_name=name)


def probe(path, output, name=None):
    from pedalboard import VST3Plugin

    if name is None:
        options = VST3Plugin.get_plugin_names_for_file(path)
        if len(options) > 1:
            Path(output).write_text(json.dumps(dict(options=options)))
            return
    plug = load(path, name)
    knobs = {key: float(p.raw_value) for key, p in plug.parameters.items()}
    Path(output).write_text(json.dumps(dict(instrument=plug.is_instrument, knobs=knobs)))


def samples(path):
    mixes = json.loads(Path(path).read_text(encoding="utf8")).get("studio_mix", {})
    decoded = {}
    for key, mix in mixes.items():
        data = mix.get("sample")
        if not data:
            continue
        raw = base64.b64decode(data["pcm"], validate=True)
        if data["channels"] not in (1, 2) or not 0 < len(raw) <= 44100 * 30 * data["channels"] * 2:
            raise ValueError("Некорректный формат семпла.")
        decoded[key] = np.frombuffer(raw, "<i2").reshape(-1, data["channels"]).T.astype("f") / 32768
    return decoded


class Channel:
    def __init__(self, track, factor, delay, rate):
        self.rate = rate
        self.delay = np.zeros((2, delay), dtype="f")
        self.head = 0
        self.role = track.role
        self.kick = track.role == "drums" and (
            track.name.lower() in ("kick", "бочка")
            or bool(track.notes)
            and all(n.pitch in (35, 36) for n in track.notes)
        )
        self.factor = factor
        self.sample = None
        self.curves = {}
        self.performance = None
        self.profile55 = None
        self.automated = set()
        self.notes = sorted(
            [(round(n.start * factor), round(n.end * factor), n) for n in track.notes],
            key=lambda item: item[0],
        )
        self.starts = [n[0] for n in self.notes]
        self.lookback = max((b - a for a, b, _ in self.notes), default=0) + rate // 2
        self.plugins = {}
        self.monitor = None
        self.frozen = None
        self.cache_path = None
        self.tone = None
        self.processor = None
        self.reset = True

    def response55(self, profile):
        self.profile55 = profile
        if profile and "realism55" in self.curves and "type54" in self.curves:
            family = realism55.FAMILIES[round(4 * self.curves["type54"][1, 0])]
            weights, samples = profile
            self.performance = realism55.prepare(
                self.notes, self.rate, family, weights, samples.get(family, {})
            )

    def configure(self, settings):
        self.settings = settings
        self.lookback = max(
            self.lookback, round(2.1 * self.rate) if settings.get("one_shot") else 0
        )
        self.curves = {
            k: np.asarray(points, dtype=float).T
            for k, points in settings.get("curves", {}).items()
            if points
        }
        if self.profile55 and self.performance is None:
            self.response55(self.profile55)
        self.drops48 = []
        if "rise" in self.curves and "impact48" in self.curves:
            ticks, levels = self.curves["rise"]
            self.drops48 = [
                round(ticks[i] * self.factor)
                for i in range(1, len(ticks))
                if levels[i - 1] > 0 and levels[i] == 0
            ]
        self.voice51 = (
            {"arp": "chords", "counter": "lead"}.get(self.role, self.role)
            if "color51" in self.curves or "scan52" in self.curves
            else self.role
        )
        self.patch38 = (
            synth38.profile(self.curves)
            if self.voice51 in synth38.PATCHES and settings.get("instrument", "auto") == "auto"
            else None
        )
        self.lab54 = None
        if self.patch38 and all(
            k in self.curves for k in (*lab54.PARTIALS, *lab54.CONTROLS, "type54", "family53")
        ):
            self.lab54 = lab54.tables([self.curves[k][1, 0] for k in lab54.PARTIALS])
        self.wave52 = None
        if self.patch38 and all(
            k in self.curves for k in (*timbre52.SECOND, "scan52", "detune52", "mod52")
        ):
            self.wave52 = tuple(self.curves[k][1, 0] for k in timbre52.SECOND)
            synth38.validate({"lead": self.wave52})
        self.drum_room = (
            self.role == "drums"
            and "room48" in self.curves
            and settings.get("instrument") == "sample"
        )
        if (self.patch38 or self.drum_room) and not getattr(self, "room38", None):
            from pedalboard import Reverb

            self.room38 = Reverb(
                room_size=0.66 if self.role == "pad" else 0.46,
                damping=0.62,
                wet_level=0.42,
                dry_level=0,
                width=1,
            )
        elif not self.patch38 and not self.drum_room:
            self.room38 = None
        self.bend39 = (
            expression39.phase_curve(self.curves["bend39"]) if "bend39" in self.curves else None
        )
        self.spectrum37 = resynth37.spectrum(self.curves)
        self.lfo = synth35.phase_curve(self.curves.get("lfo"))
        path = settings.get("frozen")
        if path != self.cache_path:
            if self.monitor:
                self.monitor = type(self.monitor)()
            self.frozen = None
            self.cache_path = None
            if path:
                try:
                    count = Path(path).stat().st_size
                    if count == settings["cache_bytes"] and count > 0 and count % 8 == 0:
                        self.frozen = np.memmap(path, dtype="<f4", mode="r", shape=(count // 8, 2))
                        self.cache_path = path
                except OSError:
                    pass  # Cache eviction must not prevent normal playback.
            self.reset = True
        if self.frozen is not None:
            self.plugins.clear()
            self.processor = None
            self.tone = None
            self.automated.clear()
            return
        tone = tuple(settings.get(k, 0) for k in ("low", "mid", "high", "compression"))
        if tone != self.tone:
            self.processor = None
            if any(tone):
                from pedalboard import (
                    Compressor,
                    HighShelfFilter,
                    LowShelfFilter,
                    PeakFilter,
                    Pedalboard,
                )

                effects = []
                for gain, hz, kind in zip(
                    tone[:3],
                    (150, 1200, 7000),
                    (LowShelfFilter, PeakFilter, HighShelfFilter),
                    strict=True,
                ):
                    if gain:
                        effects.append(kind(cutoff_frequency_hz=hz, gain_db=gain, q=0.707))
                if tone[3]:
                    amount = tone[3] / 100
                    effects.append(
                        Compressor(
                            threshold_db=-12 - 24 * amount,
                            ratio=1 + 5 * amount,
                            attack_ms=10,
                            release_ms=125,
                        )
                    )
                self.processor = Pedalboard(effects)
            self.tone = tone
        self.restore = self.automated - set(self.curves)
        self.automated = set(self.curves)
        chain = []
        for slot in settings.get("plugins", []):
            if slot["bypass"]:
                continue
            key = slot["id"]
            plug = self.plugins.get(key)
            if plug is None:
                plug = load(slot["path"], slot.get("name"))
                self.reset = True
            for name, value in slot["values"].items():
                plug.parameters[name].raw_value = value
            chain.append((key, plug))
        self.plugins = dict(chain)
        self.modulated = any(k.partition("/")[0] in self.plugins for k in self.curves if "/" in k)

    def rewind(self):
        self.reset = True
        self.delay.fill(0)
        self.head = 0

    def block(self, start, length, rng, *, pre_fader=False):
        if self.frozen is not None:
            if self.rate == RATE:
                stereo = fit(self.frozen[start : start + length].T, length)
            else:
                # Absolute positions avoid drift over loops and random seeks.
                pos = (start + np.arange(length, dtype=np.float64)) * (RATE / self.rate)
                pos = np.minimum(pos, len(self.frozen) - 1)
                idx = pos.astype(np.int64)
                frac = (pos - idx).astype("f")[:, None]
                stereo = (
                    self.frozen[idx] * (1 - frac)
                    + self.frozen[np.minimum(idx + 1, len(self.frozen) - 1)] * frac
                ).T
        else:
            stereo = self.synthesize(start, length, rng)
        if pre_fader:
            return stereo

        def value(name):
            if name not in self.curves:
                return self.settings[name]
            x, y = self.curves[name]
            return np.interp((start + np.arange(length)) / self.factor, x, y).astype("f")

        level = value("level") / 100
        pan = (value("pan") + 100) * np.pi / 400
        stereo[0] *= np.cos(pan) * level
        stereo[1] *= np.sin(pan) * level
        return stereo

    def bent_time(self, a, b, lo, hi):
        elapsed = None
        if self.bend39 is not None:
            # Integrate pitch from note onset, independent of audio block boundaries.
            ticks = np.minimum(np.arange(lo, hi), b) / self.factor
            elapsed = (
                expression39.phase_at(self.bend39, ticks)
                - expression39.phase_at(self.bend39, a / self.factor)
            ) * self.factor / self.rate + np.maximum(0, np.arange(lo, hi) - b) / self.rate
        return elapsed

    def synthesize(self, start, length, rng):
        if length > 256 and self.modulated:
            return np.concatenate(
                [
                    self.synthesize(start + i, min(256, length - i), rng)
                    for i in range(0, length, 256)
                ],
                axis=1,
            )
        cfg = self.settings

        def value(name):
            if name not in self.curves:
                return cfg[name]
            x, y = self.curves[name]
            return np.interp((start + np.arange(length)) / self.factor, x, y).astype("f")

        for slot in cfg.get("plugins", []):
            plug = self.plugins.get(slot["id"])
            if plug is None:
                continue
            prefix = slot["id"] + "/"
            for key in self.automated | self.restore:
                if key.startswith(prefix):
                    name = key[len(prefix) :]
                    if name not in plug.parameters:
                        continue
                    if key in self.curves:
                        x, y = self.curves[key]
                        plug.parameters[name].raw_value = float(
                            np.interp(start / self.factor, x, y)
                        )
                    else:
                        plug.parameters[name].raw_value = slot["values"].get(
                            name, slot.get("defaults", {}).get(name, 0)
                        )
        self.restore.clear()
        end = start + length
        active = self.notes[
            bisect.bisect_left(self.starts, start - self.lookback) : bisect.bisect_left(
                self.starts, end
            )
        ]
        chain = list(self.plugins.items())
        if chain and chain[0][1].is_instrument:
            from mido import Message

            messages = []
            for a, b, note in active:
                if b <= start and not (b == start and not self.reset):
                    continue
                if a >= start or self.reset:
                    messages.append(
                        Message(
                            "note_on",
                            note=note.pitch,
                            velocity=note.velocity,
                            time=max(0, a - start) / self.rate,
                        )
                    )
                if start <= b < end:
                    messages.append(
                        Message("note_off", note=note.pitch, time=(b - start) / self.rate)
                    )
            for name in ("bend39", "expression39"):
                if name not in self.curves:
                    continue
                x, y = self.curves[name]
                points = np.searchsorted(x, [start / self.factor, end / self.factor])
                times = list(x[points[0] : points[1]])
                if self.reset:
                    times.insert(0, start / self.factor)
                for tick in times:
                    v = np.interp(tick, x, y)
                    offset = max(0, tick * self.factor - start) / self.rate
                    messages.append(
                        Message("pitchwheel", pitch=min(8191, round(v * 16384) - 8192), time=offset)
                        if name == "bend39"
                        else Message(
                            "control_change", control=11, value=round(v * 127), time=offset
                        )
                    )
            messages.sort(key=lambda m: (m.time, {"note_off": 0, "note_on": 2}.get(m.type, 1)))
            slot_id, instrument_plugin = chain.pop(0)
            begin = time.perf_counter()
            stereo = instrument_plugin(
                messages,
                duration=length / self.rate,
                sample_rate=self.rate,
                buffer_size=BLOCK,
                reset=self.reset,
            )
            if self.monitor:
                self.monitor.times[slot_id] = (
                    self.monitor.times.get(slot_id, 0) + time.perf_counter() - begin
                )
        elif cfg.get("instrument") == "sample" and self.sample is not None:
            stereo = np.zeros((2, length), dtype="f")
            punch = value("punch50") if "punch50" in self.curves else None
            for a, b, note in active:
                lo = max(start, a)
                step = 44100 / self.rate * 2 ** ((note.pitch - cfg.get("root", 60)) / 12)
                if cfg.get("one_shot"):
                    step = 44100 / self.rate
                    b = a + int(self.sample.shape[1] / step)
                hi = min(end, b + round(0.01 * self.rate), a + int(self.sample.shape[1] / step))
                if hi <= lo:
                    continue
                frames = np.arange(lo, hi)
                indices = (frames - a) * step
                i = indices.astype(int)
                frac = indices - i
                data = (
                    self.sample[:, i] * (1 - frac)
                    + self.sample[:, np.minimum(i + 1, self.sample.shape[1] - 1)] * frac
                )
                if "impact55" in self.curves:
                    data = data + 0.20 * value("impact55")[
                        lo - start : hi - start
                    ] * realism55.percussion((frames - a) / self.rate, self.kick)
                if punch is not None:
                    data = punch50.transient(
                        data, (frames - a) / self.rate, punch[lo - start : hi - start], self.kick
                    )
                env = np.clip(1 - (frames - b) / (0.01 * self.rate), 0, 1)
                stereo[:, lo - start : hi - start] += data * env * (note.velocity / 127)
        elif self.patch38:
            stereo = np.zeros((2, length), dtype="f")
            width = value("width38") if "width38" in self.curves else np.full(length, 0.72)
            bell = value("bell47") if "bell47" in self.curves else None
            grit = value("grit47") if "grit47" in self.curves else None
            color = value("color51") if "color51" in self.curves else None
            if self.wave52:
                scan = value("scan52")
                modulation = value("mod52")
                spread = value("detune52")
            if self.lab54:
                lab = [value(k) for k in lab54.CONTROLS]
                kind = int(np.clip(round(4 * self.curves["type54"][1, 0]), 0, 4))
            amount55 = (
                value("realism55") if self.performance and "realism55" in self.curves else None
            )
            layer = None
            if all(k in self.curves for k in (*designer53.PARAMS, "mix53", "family53")):
                layer = [value(k) for k in (*designer53.PARAMS, "mix53")]
                family = round(3 * self.curves["family53"][1, 0])
            release = max(
                0.4 if layer is not None and (family == 3 or (self.lab54 and kind == 3)) else 0,
                synth38.PATCHES[self.voice51][4],
            )
            for a, b, note in active:
                lo, hi = max(a, start), min(end, b + round(self.rate * release))
                if hi <= lo:
                    continue
                t = np.arange(lo - a, hi - a, dtype=float) / self.rate
                region = slice(lo - start, hi - start)
                elapsed = self.bent_time(a, b, lo, hi)
                gain = note.velocity / 127
                if "decay41" in self.curves:
                    gain = gain * np.exp(-12 * self.curves["decay41"][1, 0] * t)
                base = synth38.voice(
                    self.voice51,
                    self.patch38,
                    note.pitch,
                    t,
                    (b - a) / self.rate,
                    self.rate,
                    width[region],
                    elapsed,
                    self.curves["drive42"][1, 0] if "drive42" in self.curves else 0,
                    bell[region] if bell is not None else None,
                    grit[region] if grit is not None else None,
                    color[region] if color is not None else None,
                    (self.wave52, scan[region], modulation[region], spread[region])
                    if self.wave52
                    else None,
                )
                if layer is not None:
                    tone, amount = designer53.voice(
                        family,
                        [v[region] for v in layer],
                        t,
                        elapsed,
                        440 * 2 ** ((note.pitch - 69) / 12),
                        (b - a) / self.rate,
                        note.velocity / 127,
                        self.rate,
                    )
                    if self.lab54:
                        controls = [v[region] for v in lab]
                        osc = lab54.voice(
                            self.lab54,
                            kind,
                            controls,
                            t,
                            elapsed,
                            440 * 2 ** ((note.pitch - 69) / 12),
                            (b - a) / self.rate,
                            note.velocity / 127,
                            self.rate,
                        )
                        tone = tone * (1 - controls[0]) + osc
                    if amount55 is not None:
                        tone = realism55.play(
                            tone,
                            note,
                            t,
                            elapsed,
                            (b - a) / self.rate,
                            self.performance[id(note)],
                            amount55[region],
                        )
                    level = {"pad": 0.42, "chords": 0.52, "counter": 0.75, "arp": 0.66}.get(
                        self.role, 0.94
                    )
                    base = base * (1 - 0.84 * amount) * gain + tone * amount * level * (
                        note.velocity / 127
                    )
                stereo[:, region] += base if layer is not None else base * gain
            if "expression39" in self.curves:
                stereo *= value("expression39")
            wet = self.room38(stereo, self.rate, buffer_size=BLOCK, reset=self.reset)
            stereo += wet * (value("space38") if "space38" in self.curves else 0.32)
        else:
            mono = np.zeros(length, dtype="f")
            preset = cfg.get("instrument") or self.role
            if preset == "auto":
                preset = self.role
            bass = (
                preset == "neural"
                or preset in VOICES
                and (preset != "sub" or "motion" in self.curves or "drive" in self.curves)
            )
            if bass:

                def macro(key, default):
                    if key not in self.curves:
                        return np.full(length, default, dtype="f")
                    return value(key)

                if preset == "neural":
                    depth37 = macro("resynth", 0) if self.spectrum37 else None
                    patch = [
                        macro(k, v) for k, v in zip(synth35.PARAMS, synth35.DEFAULT, strict=True)
                    ]
                else:
                    motion, drive = macro("motion", 0.6), macro("drive", 0.24)
            bite = value("bite50") if bass and "bite50" in self.curves else None
            sub48 = value("sub48") if bass and "sub48" in self.curves else None
            clean = np.zeros_like(mono) if sub48 is not None else None
            for a, b, note in active:
                lo, hi = max(start, a), min(end, b + int(self.rate * (0.04 if bass else 0.46)))
                if lo >= hi:
                    continue
                t = np.arange(lo - a, hi - a, dtype="f") / self.rate
                region = slice(lo - start, hi - start)
                elapsed = self.bent_time(a, b, lo, hi) if bite is not None else None
                clock = t if elapsed is None else elapsed
                if preset == "neural":
                    phase = synth35.phase_at(self.lfo, np.arange(lo, hi) / self.factor)
                    signal = synth35.synth(
                        note.pitch,
                        t,
                        (b - a) / self.rate,
                        phase,
                        [p[region] for p in patch],
                        self.rate,
                    )
                    if depth37 is not None:
                        signal = resynth37.blend(
                            signal,
                            self.spectrum37,
                            note.pitch,
                            t,
                            (b - a) / self.rate,
                            phase,
                            [p[region] for p in patch],
                            self.rate,
                            depth37[region],
                        )
                elif bass:
                    beats = np.arange(lo, hi, dtype=float) / (self.factor * 480)
                    signal = synth(
                        preset,
                        note.pitch,
                        clock,
                        (b - a) / self.rate,
                        beats,
                        motion[region],
                        drive[region],
                        self.rate,
                    )
                else:
                    signal = voice(
                        preset, note, t, (b - a) / self.rate, rng, self.bent_time(a, b, lo, hi)
                    )
                if bite is not None:
                    signal = punch50.color(
                        signal, t, note.pitch, (b - a) / self.rate, clock, bite[region]
                    )
                if clean is not None:
                    hz = 440 * 2 ** ((note.pitch - 69) / 12)
                    while hz > 72:
                        hz *= 0.5
                    env = np.minimum(1, 160 * t) * np.clip(1 - (t - (b - a) / self.rate) * 25, 0, 1)
                    phase = hz * clock
                    if preset == "808" and note.pitch <= 37:
                        phase += hz * 0.037 * (1 - np.exp(-65 * t))
                    clean[region] += np.sin(2 * np.pi * phase) * env * (note.velocity / 127)
                if bass and "impact55" in self.curves:
                    hz = 440 * 2 ** ((note.pitch - 69) / 12)
                    attack = np.sin(4 * np.pi * hz * (clock + 0.012 * (1 - np.exp(-70 * t))))
                    signal = signal + 0.19 * value("impact55")[region] * attack * np.exp(
                        -13 * t
                    ) * np.minimum(1, 400 * t) * np.clip(1 - (t - (b - a) / self.rate) * 50, 0, 1)
                mono[region] += signal * (note.velocity / 127)
            if bass and "edge47" in self.curves:
                edge = value("edge47")
                mono = mono * (1 - 0.56 * edge) + 0.38 * edge * np.tanh(mono * (1 + 5 * edge))
            if clean is not None:
                mono = 0.84 * mono + 0.51 * sub48 * clean
            stereo = np.stack([mono, mono])
        if stereo.shape[-1] != length:
            stereo = fit(stereo, length)
        if "rise" in self.curves:
            rise = value("rise")
            if rise.max() > 0:
                beat = (start + np.arange(length)) / (480 * self.factor)
                f = beat % 4
                phase = 2 * np.pi * (42 * f + 7 * f**3)
                shimmer = np.sin(phase + 0.6 * np.sin(phase * 1.47))
                noise = np.mod(np.sin((start + np.arange(length)) * 13.147) * 8912.34, 1) - 0.5
                stereo += ((0.085 * shimmer + 0.18 * noise) * rise**2)[None, :]
        for drop in self.drops48:
            if start > drop + self.rate or end < drop - self.rate * 2:
                continue
            frames = np.arange(start, end) - drop
            t = np.maximum(frames, 0) / self.rate
            impact = np.sin(2 * np.pi * (47 * t + 2.5 * (1 - np.exp(-52 * t)))) * np.exp(-8 * t)
            impact *= np.minimum(1, t * 600) * np.clip((1 - t) * 20, 0, 1)
            stereo += 0.46 * value("impact48") * impact
            if self.sample is not None and "reverse48" in self.curves:
                idx = np.floor(-frames * 44100 / self.rate).astype(int)
                mask = (frames < 0) & (idx < self.sample.shape[1])
                if mask.any():
                    rev = self.sample[:, idx[mask]] * np.minimum(
                        1, -frames[mask] / (0.004 * self.rate)
                    )
                    stereo[:, mask] += 0.81 * rev * value("reverse48")[mask]
        if self.drum_room:
            wet = self.room38(stereo, self.rate, buffer_size=BLOCK, reset=self.reset)
            stereo += wet * value("room48")
        if self.processor is not None:
            stereo = self.processor(stereo, self.rate, buffer_size=BLOCK, reset=self.reset)
        # Circular buffer with a single tempo-synchronised tap.
        echo = value("echo") / 100
        at = 0
        while at < length:
            count = min(length - at, self.delay.shape[1] - self.head)
            old = self.delay[:, self.head : self.head + count]
            dry = stereo[:, at : at + count]
            result = dry + old * (echo[at : at + count] if isinstance(echo, np.ndarray) else echo)
            old[:] = dry
            dry[:] = result
            at += count
            self.head = (self.head + count) % self.delay.shape[1]
        for slot_id, effect in chain:
            begin = time.perf_counter()
            stereo = effect(stereo, self.rate, buffer_size=BLOCK, reset=self.reset)
            if self.monitor:
                self.monitor.times[slot_id] = (
                    self.monitor.times.get(slot_id, 0) + time.perf_counter() - begin
                )
            if stereo.shape[-1] != length:
                stereo = fit(stereo, length)
        self.reset = False
        return stereo


def fit(samples, length):
    out = np.zeros((2, length), dtype="f")
    amount = min(samples.shape[-1], length)
    out[:, :amount] = samples[:, :amount]
    return out


class Engine:
    def __init__(self, song, settings, rate=RATE):
        tempo = next(e["tempo"] for e in song.tracks[0].events if e["type"] == "set_tempo")
        self.factor = rate * tempo / (song.ppq * 1e6)
        self.delay = max(1, round(song.ppq * self.factor * 0.75))
        self.rate = rate
        self.rng = {str(i): np.random.default_rng(42 + i) for i in range(1, len(song.tracks))}
        self.channels = {
            str(i): Channel(track, self.factor, self.delay, rate)
            for i, track in enumerate(song.tracks)
            if i
        }
        self.followers = {}
        self.update(settings)

    def attach(self, path):
        response = json.loads(Path(path).read_bytes()).get("realism55")
        if response:
            weights, raw = realism55.validate(response)
            profile = weights, {k: realism55.decode(v) for k, v in raw.items()}
            for channel in self.channels.values():
                channel.response55(profile)
        for key, data in samples(path).items():
            if key in self.channels:
                self.channels[key].sample = data

    def update(self, settings):
        self.enabled = set(settings)
        self.followers = {
            k: v
            for k, v in self.followers.items()
            if k in settings and settings[k].get("curves", {}).get("duck")
        }
        for key, c in self.channels.items():
            if key in settings:
                c.configure(settings[key])
            else:
                c.rewind()

    def seek(self, tick):
        self.followers.clear()
        self.frame = round(tick * self.factor)
        for c in self.channels.values():
            c.rewind()

    def pull(self, length, stems=None):
        mix = np.zeros((2, length), dtype="f")
        bass = []
        kick = None
        for key, c in self.channels.items():
            if key in self.enabled:
                if c.monitor:
                    c.monitor.times.clear()
                    begin = time.perf_counter()
                signal = c.block(self.frame, length, self.rng[key])
                if c.kick:
                    kick = signal.copy() if kick is None else kick + signal
                if c.role == "bass" and "duck" in c.curves:
                    bass.append((key, c, signal))
                else:
                    mix += signal
                    if stems is not None:
                        stems[key] = signal
                if c.monitor:
                    c.monitor.record(c, self.frame, length, time.perf_counter() - begin)
        if bass:
            # Apply after channel processing so frozen bass still responds to live kick edits.
            detector = np.max(np.abs(kick), axis=0) if kick is not None else np.zeros(length)
            ticks = (self.frame + np.arange(length)) / self.factor
            for key, c, signal in bass:
                if key not in self.followers:
                    self.followers[key] = synth35.Follower(self.rate)
                depth = np.interp(ticks, *c.curves["duck"])
                release = np.interp(ticks, *c.curves["release"]) if "release" in c.curves else 0.4
                env = self.followers[key].process(detector, release)
                ducked = signal * np.exp(-1.61 * depth * env)
                mix += ducked
                if stems is not None:
                    stems[key] = ducked
        self.frame += length
        if not np.isfinite(mix).all():
            raise ValueError("Некорректный сигнал. Отключите плагин.")
        return np.ascontiguousarray(np.tanh(mix.T * 0.72) * (31000 / 32768), dtype="f")


def stream(silent=False):
    import sounddevice as sd

    from .core import Note, Project, Track
    from .optimizer import Monitor, Prefetch

    commands = queue.SimpleQueue()

    def receive():
        try:
            for line in sys.stdin:
                commands.put(json.loads(line))
        finally:
            commands.put(None)

    threading.Thread(target=receive, daemon=True).start()
    first = commands.get()
    if first is None:
        return
    song = Project.load(first["file"])
    channels = first["channels"]
    rate = int(sd.query_devices(kind="output")["default_samplerate"])
    engine = Engine(song, channels, rate)
    engine.attach(first["file"])
    engine.seek(first["seek"])
    limits = first["loop"]
    for c in engine.channels.values():
        c.monitor = Monitor()
    ahead = deque()
    next_stats = time.monotonic() + 0.4
    played = engine.frame
    depth = 3 if first.get("safe") else 2
    underruns = 0
    next_report = 0
    cost = 0.0
    with (
        Prefetch() as prefetch,
        sd.OutputStream(
            samplerate=rate,
            blocksize=BLOCK,
            channels=2,
            dtype="float32",
            latency="high" if first.get("safe") else "low",
        ) as output,
    ):
        while True:
            while not commands.empty():
                msg = commands.get()
                if msg is None:
                    return
                if "seek" in msg or "notes" in msg or msg.get("loop", limits) != limits:
                    ahead.clear()
                    if "seek" not in msg:
                        engine.seek(played / engine.factor)
                if "end" in msg:
                    song.tracks[0].end = msg["end"]
                if "notes" in msg:
                    for key, notes in msg["notes"].items():
                        track = Track("", [Note(*n) for n in notes], role=engine.channels[key].role)
                        new = Channel(track, engine.factor, engine.delay, rate)
                        new.monitor = Monitor()
                        new.sample = engine.channels[key].sample
                        new.curves = engine.channels[key].curves
                        new.response55(engine.channels[key].profile55)
                        new.plugins = engine.channels[key].plugins
                        engine.channels[key] = new
                if "channels" in msg:
                    engine.update(msg["channels"])
                if "seek" in msg:
                    engine.seek(msg["seek"])
                    played = engine.frame
                limits = msg.get("loop", limits)
            left, right = limits or (0, song.tracks[0].end)
            if limits and engine.frame < round(left * engine.factor):
                engine.seek(left)
            remaining = round(right * engine.factor) - engine.frame
            if remaining > 0 and len(ahead) < depth:
                begin = time.perf_counter()
                samples = engine.pull(min(BLOCK, remaining))
                cost = 0.92 * cost + 0.08 * (time.perf_counter() - begin) * rate / len(samples)
                ahead.append((engine.frame, samples))
                if len(ahead) < depth:
                    continue
            if not ahead:
                if not limits:
                    break
                engine.seek(left)
                played = engine.frame
                continue
            played, samples = ahead.popleft()
            peak = float(np.max(np.abs(samples)))
            if silent:
                samples.fill(0)
            underruns += int(output.write(samples))
            if time.monotonic() >= next_report:
                print(
                    "POS",
                    round(played / engine.factor),
                    round(peak * 100),
                    underruns,
                    round(cost * 100),
                    flush=True,
                )
                next_report = time.monotonic() + 0.033
            if time.monotonic() >= next_stats:
                prefetch.request(engine, RATE)
                print(
                    "LOAD",
                    json.dumps(
                        {
                            k: c.monitor.snapshot(c, engine.frame, BLOCK)
                            for k, c in engine.channels.items()
                            if k in engine.enabled
                        }
                    ),
                    flush=True,
                )
                next_stats = time.monotonic() + 0.5
        output.stop()
    print("END", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(*sys.argv[2:])
    else:
        stream("--silent" in sys.argv)
