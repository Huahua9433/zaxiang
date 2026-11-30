"""Offline compensation of paired, decoded samples; keep invalid rows visible."""
import argparse
import json
from pathlib import Path
from .common import new_path, read_json, rows, sha256
from .core import Calibration, compensate_sample


def replay(source, calibration_path, out):
    calibration = Calibration(read_json(calibration_path))
    with Path(out).open("x") as stream:
        stream.write(json.dumps({"event": "compensation_session", "input_sha256": sha256(source),
                                 "calibration_sha256": sha256(calibration_path), "filter": "none"})+"\n")
        for row in rows(source):
            if row.get("event") != "sample":
                result = row
            else:
                try:
                    result = compensate_sample(calibration, row)
                except (ValueError, KeyError, TypeError) as exc:
                    result = {**row, "valid": False, "compensation_error": str(exc)}
            stream.write(json.dumps(result, allow_nan=False)+"\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired_jsonl", type=Path)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out = a.out or new_path("validation", "ft_compensated", ".jsonl")
    replay(a.paired_jsonl, a.calibration, out)
    print(out)


if __name__ == "__main__":
    main()
