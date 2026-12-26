"""MusicXML partwise import, including standard MXL containers."""

from fractions import Fraction
from math import lcm
from zipfile import ZipFile

from defusedxml import ElementTree as ET

from .core import Note, Project, Track


def _xml(path):
    limit = 32 * 1024 * 1024
    if path.suffix.lower() == ".mxl":
        with ZipFile(path) as z:

            def member(name):
                if z.getinfo(name).file_size > limit:
                    raise ValueError("Oversized MXL member")
                return z.read(name)

            root = ET.fromstring(member("META-INF/container.xml"))
            raw = member(root.find(".//{*}rootfile").attrib["full-path"])
    else:
        if path.stat().st_size > limit:
            raise ValueError("Oversized XML score")
        raw = path.read_bytes()
    root = ET.fromstring(raw)
    if root.tag != "score-partwise":
        raise ValueError("Expected score-partwise")
    return ET.tostring(root, encoding="unicode")


def read_score(path, *, skip_grace=False, phrase_ends=None, skip_zero=False):
    from music21 import converter, meter, note, stream, tempo

    score = converter.parseData(_xml(path), format="musicxml").toSoundingPitch()
    ppq = 480

    def quarter(value):
        nonlocal ppq
        value = Fraction(value).limit_denominator(32767)
        ppq = lcm(ppq, value.denominator)
        if ppq > 32767:
            raise ValueError("Score needs PPQ above MIDI limit")
        return value

    parts = []
    controls = {}
    pickup = 0
    for i, p in enumerate(score.parts):
        if i >= 15:
            raise ValueError("Too many melodic parts for MIDI")
        channel = i + (i >= 9)
        inst = p.getInstrument()
        program = inst.midiProgram or 0
        first = p.getElementsByClass(stream.Measure).first()
        if i == 0 and first is not None and first.paddingLeft:
            pickup = quarter(first.duration.quarterLength)
        for obj in p.recurse().getElementsByClass((meter.TimeSignature, tempo.MetronomeMark)):
            pos = quarter(obj.getOffsetInHierarchy(p))
            if isinstance(obj, meter.TimeSignature):
                controls[pos, "time_signature"] = dict(
                    numerator=obj.numerator, denominator=obj.denominator
                )
            elif obj.getQuarterBPM():
                controls[pos, "set_tempo"] = dict(tempo=round(60000000 / obj.getQuarterBPM()))
        part = p.stripTies(inPlace=False, matchByPitch=True)
        notes = []
        for event in part.recurse().notes:
            if event.duration.isGrace:
                if skip_grace:
                    continue
                raise ValueError("Grace notes need explicit playback durations")
            start = quarter(event.getOffsetInHierarchy(part))
            end = start + quarter(event.duration.quarterLength)
            if (
                i == 0
                and phrase_ends is not None
                and any(x.__class__.__name__ == "Fermata" for x in event.expressions)
            ):
                phrase_ends.append(end)
            if skip_zero and end == start:
                continue
            voice = event.getContextByClass(stream.Voice)
            for n in getattr(event, "notes", [event]):
                if not isinstance(n, note.Note) or n.pitch.ps != n.pitch.midi:
                    raise ValueError("Unsupported unpitched or microtonal notation")
                notes.append(
                    (
                        start,
                        end,
                        n.pitch.midi,
                        n.volume.velocity or 80,
                        str(voice.id) if voice else "",
                    )
                )
        parts.append((p.partName or str(i + 1), program, channel, notes, quarter(p.highestTime)))
    if not parts:
        raise ValueError("No score parts")
    tracks = [
        Track(
            "Conductor",
            events=[
                dict(type=kind, time=int(pos * ppq), **v)
                for (pos, kind), v in sorted(controls.items())
            ],
        )
    ]
    for name, program, ch, notes, end in parts:
        tracks.append(
            Track(
                name,
                sorted(
                    Note(int(s * ppq), int(e * ppq), p, v, ch, voice=voice)
                    for s, e, p, v, voice in notes
                ),
                [dict(type="program_change", time=0, channel=ch, program=program)],
                int(end * ppq),
            )
        )
    return Project(ppq, tracks, int(pickup * ppq))


def write_score(project, path):
    """Export a notation view of pitched parts. MIDI automation stays in .bard."""
    from music21 import instrument, meter, note, stream, tempo

    score = stream.Score()
    for i, t in enumerate(project.tracks):
        if not t.notes:
            continue
        part = stream.Part(id=f"P{i + 1}")
        part.partName = t.name
        for track in project.tracks:
            for e in track.events:
                offset = Fraction(e["time"], project.ppq)
                if e["type"] == "time_signature":
                    part.insert(offset, meter.TimeSignature(f"{e['numerator']}/{e['denominator']}"))
                elif e["type"] == "set_tempo":
                    part.insert(offset, tempo.MetronomeMark(number=60000000 / e["tempo"]))
        for e in t.events:
            if e["type"] == "program_change":
                part.insert(
                    Fraction(e["time"], project.ppq),
                    instrument.instrumentFromMidiProgram(e["program"]),
                )
        for n in t.notes:
            if n.channel == 9:
                raise ValueError("Percussion notation export is not supported")
            obj = note.Note(n.pitch, quarterLength=Fraction(n.end - n.start, project.ppq))
            obj.volume.velocity = n.velocity
            part.insert(Fraction(n.start, project.ppq), obj)
        if part.getOverlaps():
            part.makeVoices(inPlace=True)
        score.insert(0, part)
    if not score.parts:
        raise ValueError("No pitched parts")
    from music21.musicxml.m21ToXml import GeneralObjectExporter

    path.write_bytes(GeneralObjectExporter(score).parse())
