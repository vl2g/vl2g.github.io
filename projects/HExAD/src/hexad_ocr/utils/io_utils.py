"""File I/O helpers: YAML/JSON/JSONL/CSV with crash-safe semantics."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import yaml


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at top level.")
    return data


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via temp file + rename so readers never observe a partial file."""
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def dump_yaml(data: Mapping[str, Any], path: str | Path) -> None:
    text = yaml.safe_dump(dict(data), allow_unicode=True, sort_keys=False)
    _atomic_write_text(Path(path), text)


def dump_json(data: Any, path: str | Path) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, default=_json_default) + "\n"
    _atomic_write_text(Path(path), text)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    # numpy scalars / arrays without importing numpy at module import time
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def append_jsonl(record: Mapping[str, Any], path: str | Path) -> None:
    """Append one record under an exclusive lock and fsync, so a completed sheet survives a
    crash and concurrent shard processes never interleave lines."""
    path = Path(path)
    ensure_dir(path.parent)
    payload = (json.dumps(record, ensure_ascii=False, default=_json_default) + "\n").encode("utf-8")
    with open(path, "ab+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            # A writer killed mid-record leaves a partial tail; drop it so it never merges with this record.
            _truncate_partial_tail(handle)
            handle.seek(0, os.SEEK_END)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def repair_jsonl_tail(path: str | Path) -> int:
    """Truncate a trailing partial line left by an interrupted write.

    Returns the number of bytes removed (0 if the file was intact or absent).
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with open(path, "rb+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            return _truncate_partial_tail(handle)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _truncate_partial_tail(handle) -> int:
    handle.seek(0, os.SEEK_END)
    size = handle.tell()
    if size == 0:
        return 0
    handle.seek(size - 1)
    if handle.read(1) == b"\n":
        return 0
    pos, chunk, last_nl = size - 1, 4096, -1
    while pos > 0 and last_nl < 0:
        start = max(0, pos - chunk)
        handle.seek(start)
        buf = handle.read(pos - start)
        idx = buf.rfind(b"\n")
        if idx >= 0:
            last_nl = start + idx
        pos = start
    new_size = last_nl + 1 if last_nl >= 0 else 0
    handle.truncate(new_size)
    return size - new_size


def iter_jsonl(path: str | Path) -> Iterator[tuple[int, dict[str, Any] | None]]:
    """Yield (line_number, record) pairs; record is None for undecodable/unparsable lines.

    Reads bytes so a corrupt line (e.g. cut inside a multi-byte character) is
    isolated instead of aborting the whole read. A final line without a
    newline may still be being written by another process and is ignored.
    """
    path = Path(path)
    if not path.exists():
        return
    with open(path, "rb") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.endswith(b"\n"):
                return
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                yield line_no, None
                continue
            yield line_no, record if isinstance(record, dict) else None


def write_jsonl(records: Iterable[Mapping[str, Any]], path: str | Path) -> int:
    """Atomically (re)write a whole JSONL file; returns the number of records."""
    lines = [json.dumps(r, ensure_ascii=False, default=_json_default) for r in records]
    _atomic_write_text(Path(path), "".join(line + "\n" for line in lines))
    return len(lines)


def write_csv(rows: Iterable[Mapping[str, Any]], path: str | Path, fieldnames: Sequence[str]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(data: Any) -> str:
    """Deterministic short hash of a JSON-serialisable object."""
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, default=_json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
