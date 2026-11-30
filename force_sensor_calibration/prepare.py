"""Decode verified protocol, timestamp-pair static feedback, retain quality data."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .common import CONFIG, new_path, read_json, rows, sha256, write_json
from .core import vector
from .decoder import load_decoder


def prepare(raw_path, output, decoder=None, diagnostic=False):
    cfg = read_json(CONFIG)
    raw = list(rows(raw_path))
    sessions = [r for r in raw if r["event"] == "session"]
    if len(sessions) != 1:
        raise ValueError("Require exactly one capture session")
    captured = sessions[0]["sensor_config"]
    # Raw communication may be collected before the protocol is available.
    # Never reinterpret a changed mounting/assembly; verification flags and the
    # later-supplied protocol/identity may be filled in without losing raw bytes.
    for key in ("R_link6_sensor", "gravity_linear_m_s2", "press_direction_linear", "origin_link6_m", "can_id"):
        if captured[key] != cfg[key]:
            raise ValueError(f"Capture geometry changed ({key}); recollect")
    for key in ("sensor_model", "sensor_serial", "tool_assembly_id"):
        if captured.get(key) is not None and captured[key] != cfg[key]:
            raise ValueError(f"Capture identity changed ({key}); recollect")
    if sessions[0].get("can_only") or not any(r["event"] == "session_end" for r in raw):
        raise ValueError("Require completed joint+CAN capture")
    decoder = decoder or load_decoder(cfg, diagnostic=diagnostic)
    ends = {r["pose_id"]: r for r in raw if r["event"] == "pose_end"}
    joints = {p: [r for r in raw if r["event"] == "joint" and r["pose_id"] == p] for p in ends}
    decoded = []
    for r in raw:
        if r["event"] == "can":
            decoded.extend(decoder.feed(r))
    if hasattr(decoder, "finish"):
        decoded.extend(decoder.finish())
    decoded_path = new_path("decoded", "ft_decoded", ".jsonl")
    with decoded_path.open("x") as stream:
        for r in decoded:
            stream.write(json.dumps(r, allow_nan=False) + "\n")
    summaries, accepted, paired_samples = [], [], []
    for pose_id, end in ends.items():
        reasons, paired = [], []
        incomplete_frames = 0
        jrows = joints[pose_id]
        # Recheck availability rather than inheriting an old drift-based reject
        # flag. Historical raw data and its original flag remain unchanged.
        if end.get("joint_samples", len(jrows)) < 2 or end.get("can_frames", 1) <= 0:
            reasons.append("missing feedback/CAN frames")
        # Validate observed order, not only nearest-neighbor distances.
        jts = np.array([r["timestamp_ns"] for r in jrows], dtype=np.int64)
        if len(jts) < 2 or np.any(np.diff(jts) <= 0):
            reasons.append("invalid feedback timestamps")
        force_rows = [r for r in decoded if r.get("pose_id") == pose_id]
        last_time = None
        for r in force_rows:
            sample = {**r, "event": "sample", "phase": sessions[0].get("purpose", "calibration"),
                      "feedback_freshness": sessions[0]["feedback_freshness"]}
            if not r.get("valid") or not r.get("complete") or not r.get("source_frame_indices"):
                incomplete_frames += 1
                paired_samples.append({**sample, "valid": False, "pair_error": "invalid/incomplete decoded frame"})
                continue
            ts = int(r["timestamp_ns"])
            if last_time is not None and ts <= last_time:
                reasons.append("non-increasing force timestamps")
            last_time = ts
            if r.get("checksum_ok") is False or (r.get("frame_loss_count") or 0) > 0:
                reasons.append("checksum failure/frame loss")
            if (r.get("observed_counter_gap") or 0) > 0:
                reasons.append("observed counter discontinuity")
            if len(jts) < 2 or not jts[0] <= ts <= jts[-1]:
                # Boundary frames are retained in decoded log; not falsely paired.
                paired_samples.append({**sample, "valid": False, "pair_error": "outside observed feedback window"})
                continue
            k = int(np.argmin(abs(jts-ts)))
            if abs(int(jts[k])-ts)/1e9 > cfg["max_pair_skew_s"]:
                reasons.append("force/feedback skew")
                paired_samples.append({**sample, "valid": False, "pair_error": "feedback skew"})
                continue
            paired.append((vector(jrows[k]["q_rad"], 6, "q"), vector(r["wrench_sensor"], 6, "wrench")))
            paired_samples.append({**sample, "q_timestamp_ns": int(jts[k]), "q_rad": jrows[k]["q_rad"]})
        if len(paired) < cfg["min_pose_samples"]:
            reasons.append("insufficient paired samples")
        report = {"pose_id": pose_id, "decoded_count": len(force_rows), "paired_count": len(paired),
                  "incomplete_decoded_count": incomplete_frames,
                  "unpaired_count": len(force_rows)-len(paired), "device_loss_known": bool(force_rows) and all(
                      r.get("frame_loss_count") is not None for r in force_rows),
                  "joint_drift_rad": end.get("joint_drift_rad"),
                  "observed_duration_s": (int(jts[-1])-int(jts[0]))/1e9 if len(jts)>1 else 0}
        if paired:
            q = np.array([x[0] for x in paired])
            f = np.array([x[1] for x in paired])
            std = f.std(axis=0)
            report["paired_joint_drift_rad"] = float(np.max(np.ptp(q, axis=0)))
            if np.any(std[:3] > cfg["max_pose_force_std_N"]) or np.any(std[3:] > cfg["max_pose_torque_std_Nm"]):
                reasons.append("wrench noise")
            report["wrench_std"] = std.tolist()
            report["q_mean"] = q.mean(axis=0).tolist()
            report["wrench_mean"] = f.mean(axis=0).tolist()
            if not reasons:
                accepted.append([pose_id, *q.mean(axis=0), *f.mean(axis=0)])
        report["rejection_reasons"] = sorted(set(reasons))
        summaries.append(report)
    output = Path(output)
    paired_path = new_path("decoded", "ft_paired", ".jsonl")
    with paired_path.open("x") as stream:
        stream.write(json.dumps({"event": "paired_session", "source_raw_sha256": sha256(raw_path),
                                 "diagnostic_only": diagnostic, "sensor_config": cfg})+"\n")
        for sample in paired_samples:
            stream.write(json.dumps(sample, allow_nan=False)+"\n")
    metadata = {"schema_version": 1, "sensor_config": cfg, "diagnostic_only": diagnostic,
                "capture_sensor_config": captured, "raw_path": str(Path(raw_path).resolve()),
                "raw_sha256": sha256(raw_path), "decoded_path": str(decoded_path),
                "decoded_sha256": sha256(decoded_path), "model_sha256": sessions[0]["model_sha256"],
                "paired_path": str(paired_path), "paired_sha256": sha256(paired_path),
                "joint_mapping": sessions[0]["joint_mapping"], "poses": summaries,
                "accepted_poses": len(accepted), "purpose": sessions[0].get("purpose", "calibration"),
                "feedback_freshness": sessions[0]["feedback_freshness"]}
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pose_id", *[f"q{i}" for i in range(1, 7)], "Fx", "Fy", "Fz", "Tx", "Ty", "Tz"])
        writer.writerows(accepted)
    metadata["csv_sha256"] = sha256(output)
    write_json(str(output)+".meta.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--diagnostic", action="store_true", help="Allow observational HKVL pairing; candidate fitting only, never activate")
    a = parser.parse_args(argv)
    out = a.out or new_path("poses", "ft_pose_means", ".csv")
    result = prepare(a.raw, out, diagnostic=a.diagnostic)
    print(f"Accepted {result['accepted_poses']} poses: {out}; rejected poses retained in sidecar")


if __name__ == "__main__":
    main()
