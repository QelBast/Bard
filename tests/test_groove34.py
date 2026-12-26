import json
import os
import time
from copy import deepcopy

import numpy as np
import pytest

from bard.core import Note, Project, Track
from bard.groove34 import arrange, predict, validate
from trainer import cache34 as cache
from trainer.groove34 import learn
from trainer.main import Job


def produce(folder):
    for name in cache.FILES:
        (folder / name).write_bytes(b"test")


def test_cache(tmp_path):
    src = tmp_path / "song.wav"
    src.write_bytes(b"song")
    root = tmp_path / cache.NAME
    with cache.locked(root):
        first = cache.key(src, "v1")
        p, hit = cache.obtain(root, first, produce)
        assert not hit
        assert cache.obtain(root, first, None) == (p, True)
        q, _ = cache.obtain(root, cache.key(src, "v2"), produce)
        src.write_bytes(b"new")
        assert cache.key(src, "v1") != first
        os.utime(p / cache.MARK, (1, 1))
        assert cache.cleanup(root, 10**6, 30, {first}) == 0
        assert cache.cleanup(root, 10**6, 30) > 0
        assert not p.exists() and q.exists()
        p, _ = cache.obtain(root, first, produce)
        old = time.time() - 600
        os.utime(q / cache.MARK, (old, old))
        assert cache.cleanup(root, cache.inspect(p)[1], 30) > 0
        assert p.exists() and not q.exists()
        (p / cache.FILES[0]).write_bytes(b"edit")
        with pytest.raises(ValueError):
            cache.obtain(root, first, None)
        assert not cache.cleanup(root, 0, 0)
        assert src.read_bytes() == b"new"
        assert (p / cache.FILES[0]).read_bytes() == b"edit"


def test_lock_failure(tmp_path):
    with cache.locked(tmp_path):
        with pytest.raises(RuntimeError), cache.locked(tmp_path):
            pass

        def fail(p):
            produce(p)
            raise RuntimeError

        with pytest.raises(RuntimeError):
            cache.obtain(tmp_path, "a" * 64, fail)
        assert not list(tmp_path.glob("pending-*"))
        other = tmp_path / ("b" * 64)
        other.mkdir()
        (other / "keep.wav").write_bytes(b"user")
        assert cache.cleanup(tmp_path, 0, 0) == 0
        assert (other / "keep.wav").exists()


def test_model():
    rng = np.random.default_rng(3)
    bars = np.zeros((64, 16, 4))
    bars[:, :, 0] = rng.random((64, 16)) < 0.25
    bars[:, :, 3] = bars[:, :, 0]
    g = validate(learn([(bars, 0.1)], 32, "cpu"))
    assert len(json.dumps(g)) < 5000
    x = np.zeros((16, 3))
    x[5, 0] = 1
    assert predict(g, x)[5] > predict(g, x)[6] + 0.4
    with pytest.raises(ValueError):
        validate(dict(g, v=[1]))
    song = Project(
        480,
        [
            Track("t"),
            Track("kick", [Note(600, 690, 36, 100)], role="drums"),
            Track("sn"),
            Track("hat"),
            Track("perc"),
            Track("bass", [Note(480, 620, 38, 95)], role="bass", end=1920),
        ],
    )
    old = deepcopy(song)
    sections = [dict(name="Verse", first_bar=1, bars=1)]
    arrange(song, sections, g, 0, [], 9)
    assert song == old
    arrange(song, sections, g, 100, [1, 5], 9)
    assert song == old
    changes = arrange(song, sections, g, 100, [1], 9)
    assert changes[-1] and song.tracks[5].notes[0].start == 612 and song.tracks[1] == old.tracks[1]
    assert learn([(np.zeros_like(bars), 0)], 1, "cpu") is None


def test_settings(tmp_path):
    if not (tmp_path.cwd() / ".venv-cuda/Scripts/python.exe").exists():
        pytest.skip("Windows CUDA")
    job = Job("stems33", "cuda", 4, tmp_path, cache_mib=300, cache_days=2, keep_stems=True)
    assert "--keep-stems" in job.args and "300" in job.args
    with pytest.raises(ValueError):
        Job("stems33", "cuda", 4, tmp_path, cache_days=-1)
