"""Managed separation cache. Only entries with our own manifest are reclaimable."""

import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from uuid import uuid4

FILES = ("bass.wav", "drums.wav", "other.wav", "vocals.wav")
MARK = "bard-stems-v1.json"
NAME = ".bard-stems34"
LIMIT = 4096
DAYS = 30


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(source, model):
    return hashlib.sha256(f"separation-v1:{model}:{digest(source)}".encode()).hexdigest()


def link(p):
    return p.is_symlink() or getattr(p, "is_junction", lambda: False)()


@contextmanager
def locked(root):
    root.mkdir(exist_ok=True, parents=True)
    lock = root / "lock"
    if link(root) or link(lock):
        raise ValueError("Недопустимый каталог кэша")
    with lock.open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError("Дождитесь завершения другого разделения") from e
        # A killed Trainer may leave a partial render. No other writer has the lock.
        for pending in root.glob("pending-*"):
            discard(pending)
        yield


def discard(p):
    if not re.fullmatch("pending-[a-f0-9]{32}", p.name) or link(p) or not p.is_dir():
        return
    token = p / "owner"
    try:
        if link(token) or token.read_text() != p.name:
            return
        if any(
            link(q) or not q.is_file() or q.name not in (*FILES, MARK, "owner") for q in p.iterdir()
        ):
            return
        for n in (*FILES, MARK, "owner"):
            (p / n).unlink(missing_ok=True)
        p.rmdir()
    except (OSError, ValueError):
        pass


def inspect(folder, verify=False):
    if not re.fullmatch("[a-f0-9]{64}", folder.name) or link(folder) or not folder.is_dir():
        return None
    try:
        paths = list(folder.iterdir())
        if {f.name for f in paths} != {*FILES, MARK} or any(
            link(f) or not f.is_file() for f in paths
        ):
            return None
        marker = folder / MARK
        data = json.loads(marker.read_text(encoding="utf8"))
        if data["key"] != folder.name:
            return None
        for name in FILES:
            path = folder / name
            if data["files"][name][0] != path.stat().st_size or (
                verify and digest(path) != data["files"][name][1]
            ):
                return None
        return marker.stat().st_mtime, sum(p.stat().st_size for p in paths)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def cleanup(root, limit, days, keep=()):
    if limit < 0 or days < 0 or link(root):
        raise ValueError("Проверьте параметры очистки")
    entries = []
    for p in root.iterdir():
        info = inspect(p)
        if info:
            entries.append((*info, p))
    size = sum(v for _, v, _ in entries)
    freed = 0
    for stamp, n, p in sorted(entries):
        if p.name in keep or (size <= limit and stamp >= time.time() - days * 86400):
            continue
        if not inspect(p, True):
            continue
        try:
            for name in (*FILES, MARK):
                (p / name).unlink()
            p.rmdir()
        except OSError:
            continue
        freed += n
        size -= n
    return freed


def obtain(root, k, produce):
    if not re.fullmatch("[a-f0-9]{64}", k):
        raise ValueError("Ключ кэша")
    folder = root / k
    if inspect(folder, True):
        (folder / MARK).touch()
        return folder, True
    if folder.exists() or link(folder):
        raise ValueError(f"Запись кэша изменена. Переместите её в другую папку: {folder}")
    staging = root / ("pending-" + uuid4().hex)
    try:
        staging.mkdir()
        (staging / "owner").write_text(staging.name)
        produce(staging)
        files = {name: [(staging / name).stat().st_size, digest(staging / name)] for name in FILES}
        (staging / MARK).write_text(json.dumps(dict(key=k, files=files)), encoding="utf8")
        (staging / "owner").unlink()
        staging.rename(folder)
    finally:
        discard(staging)
    return folder, False
