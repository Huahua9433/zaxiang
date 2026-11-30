"""Diagnose CAN-only captures without inventing joint positions or calibration."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .common import new_path, rows, sha256, write_json
from .decoder import load_decoder


def inspect(source, out):
    decoder = load_decoder(diagnostic=True)
    raw = [r for r in rows(source) if r.get("event") == "can"]
    decoded = []
    for row in raw:
        decoded.extend(decoder.feed(row))
    decoded.extend(decoder.finish())
    paired = [r for r in decoded if r.get("valid") and r.get("complete")]
    decoded_path = new_path("decoded", "ft_can_diagnostic", ".jsonl")
    with decoded_path.open("x") as stream:
        for row in decoded:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
    report = {"raw_source": str(Path(source).resolve()), "raw_sha256": sha256(source),
              "raw_frames": len(raw), "complete_pairs": len(paired),
              "invalid_records": dict(Counter(r.get("reason") for r in decoded if not r.get("valid"))),
              "decoded_path": str(decoded_path),
              "scope": "Uncompensated six-axis diagnostics only; no joint pose, tare, mass or COM inferred"}
    if len(raw)>1:
        report["observed_host_frame_hz"] = (len(raw)-1)/((raw[-1]["timestamp_ns"]-raw[0]["timestamp_ns"])/1e9)
    if paired:
        wrench=np.array([r["wrench_sensor"] for r in paired])
        report.update(raw_wrench_mean=wrench.mean(axis=0).tolist(), raw_wrench_std=wrench.std(axis=0).tolist(),
                      observed_counter_gaps=sum(r.get("observed_counter_gap") or 0 for r in paired),
                      observed_counter_wraps=sum(b["sequence"]<a["sequence"] for a,b in zip(paired,paired[1:])),
                      pair_interval_ms_max=max(r["pair_interval_ns"] for r in paired)/1e6,
                      first_pair=paired[0])
        if len(paired)>1:
            report["observed_host_pair_hz"]=(len(paired)-1)/((paired[-1]["timestamp_ns"]-paired[0]["timestamp_ns"])/1e9)
    write_json(out,report)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args(argv)
    out=a.out or new_path("reports","can_diagnostic",".json")
    print(json.dumps(inspect(a.raw,out),ensure_ascii=False,indent=2))
    print(out)


if __name__ == "__main__":
    main()
