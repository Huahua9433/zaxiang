"""Paths and strict serialization shared by the offline and acquisition tools."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
CONFIG = HOME / "config/sensor.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Calibration data must never silently overwrite an earlier experiment.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def new_path(category, prefix, suffix):
    return HOME / "data" / category / (prefix + "_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + suffix)


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: invalid JSON; do not discard rows") from exc
