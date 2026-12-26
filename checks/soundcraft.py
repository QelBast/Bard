from pathlib import Path
from struct import pack
import subprocess
import json
import tempfile

cli = Path(r"D:\ArtCraft\SoundCraft\soundcraft-cli.exe")
def chunk(tag, data):
    return tag + pack(">I", len(data)) + data

def fixture():
    end = bytes.fromhex("00 ff 2f 00")
    data = chunk(b"MThd", pack(">HHH", 1, 3, 480))
    data += chunk(b"MTrk", bytes.fromhex("00 ff 51 03 09 27 c0") + end)
    for ch, name, pitch, velocity in [(0, b"ProbeA", 48, 78), (1, b"ProbeB", 72, 96)]:
        events = bytes([0,255,3,len(name)]) + name
        events += bytes([0,144+ch,pitch,velocity,129,112,128+ch,pitch,0])
        data += chunk(b"MTrk", events + end)
    return data



def run(*args):
    return subprocess.check_output([cli, "run", *args], encoding="utf-8")

def check():
    with tempfile.TemporaryDirectory() as d:
        mid = Path(d) / "probe.mid"
        project = mid.with_suffix(".scraft")
        mid.write_bytes(fixture())
        run("--cmd", "file.import_midi=" + json.dumps({"path": str(mid)}), "--save", project)
        mid.unlink()
        session = json.loads(run("--in", project, "--inspect"))
        assert session["tempo"][0]["bpm"] == 100
        assert [t["name"] for t in session["tracks"]] == ["ProbeA", "ProbeB"]
        for ch, track in enumerate(session["tracks"]):
            clip, = track["clips"]
            assert clip["notes"] == 1
            result = run("--in", project, "--cmd", "midi.notes=" + json.dumps({"clip": clip["id"]}))
            note, = json.loads(result.split(": ", 1)[1])["notes"]
            assert (note["channel"], note["pitch"], note["velocity"]) == (ch, 48+24*ch, 78+18*ch)
            assert note["start"] == 0 and note["length"] == 480
            assert clip["length"] / session["sample_rate"] == 0.3
        print("OK: 100 BPM, two independent instrument tracks, note data and timing preserved")

if __name__ == "__main__":
    check()
