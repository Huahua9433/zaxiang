"""Fixed-window normal-force diagnostics from paired raw six-axis samples.

Required events (one each): approach_start, contact, hold_start, wipe_start,
planned_departure, trial_end. Every event/sample uses timestamp_ns. No segments
are excluded. Certification additionally requires an active validated calibration.
"""
import argparse
from pathlib import Path
import numpy as np
from .common import new_path, read_json, rows, sha256, write_json
from .core import Calibration, compensate_sample, load_active


def evaluate(records, calibration):
    issues = []
    events = {}
    times = [r.get("timestamp_ns") for r in records if r.get("timestamp_ns") is not None]
    if any(b < a for a, b in zip(times, times[1:])):
        issues.append("out_of_order_records")
    names = ["approach_start", "contact", "hold_start", "wipe_start", "planned_departure", "trial_end"]
    for name in names:
        found = [r for r in records if r.get("event") == name]
        if len(found) != 1:
            issues.append("missing_or_duplicate_"+name)
        else:
            events[name] = int(found[0]["timestamp_ns"])
    if any(r.get("event") in ("fault", "session_error", "invalid_sample") for r in records):
        issues.append("trial_fault")
    if len(events) != len(names):
        return {"passed": False, "issues": issues, "window": None}
    if any(events[b] < events[a] for a, b in zip(names, names[1:])):
        issues.append("invalid_phase_order")
    points = []
    samples = [r for r in records if r.get("event") == "sample" and
               events["approach_start"] <= r["timestamp_ns"] <= events["trial_end"]]
    for r in samples:
        try:
            corrected = compensate_sample(calibration, r)
            points.append((r["timestamp_ns"], corrected["F_press_N"], r.get("phase", "unspecified")))
        except (ValueError, KeyError, TypeError):
            issues.append("invalid_sample")
        if r.get("frame_loss_count") is None:
            issues.append("device_loss_unknown")
        elif r["frame_loss_count"] > 0:
            issues.append("device_frames_lost")
        if r.get("feedback_freshness") != "verified":
            issues.append("feedback_freshness_unverified")
        if r.get("pairing_status") != "verified":
            issues.append("frame_pairing_unverified")
    if len(points) < 2:
        return {"passed": False, "issues": issues+["insufficient_samples"]}
    t = np.array([x[0] for x in points], dtype=np.int64)
    f = np.array([x[1] for x in points])
    dt = np.diff(t)/1e9
    if np.any(dt <= 0):
        issues.append("non_increasing_sample_timestamps")
    if np.max(dt) > .02:
        issues.append("sampling_gap_over_20ms")
    if t[0]-events["approach_start"] > 20_000_000 or events["trial_end"]-t[-1] > 20_000_000:
        issues.append("incomplete_full_process_stream")
    start, end = events["contact"]+2_000_000_000, events["planned_departure"]
    window = (t >= start) & (t < end)
    if end <= start or not window.any():
        return {"passed": False, "issues": issues+["empty_statistics_window"]}
    tw, fw = t[window], f[window]
    if tw[0]-start > 20_000_000 or end-tw[-1] > 20_000_000:
        issues.append("incomplete_statistics_window")
    low_runs = []
    low_start = None
    # Left-sample hold, clipped to fixed window. Gaps still invalidate the trial.
    for stamp, force in zip(tw, fw):
        if force < 1.2 and low_start is None:
            low_start = int(stamp)
        elif force >= 1.2 and low_start is not None:
            low_runs.append({"start_ns": low_start, "end_ns": int(stamp), "duration_s": (stamp-low_start)/1e9})
            low_start = None
    if low_start is not None:
        low_runs.append({"start_ns": low_start, "end_ns": end, "duration_s": (end-low_start)/1e9})
    entered = (t >= events["contact"]) & (t <= start) & (f >= 4.8) & (f <= 7.2)
    rmse = float(np.sqrt(np.mean((fw-6)**2)))
    fraction = float(np.mean((fw >= 4.8) & (fw <= 7.2)))
    hz = float((len(t)-1)/((t[-1]-t[0])/1e9)) if t[-1] > t[0] else 0
    checks = {"entry_within_2s": bool(entered.any()),
              "hold_ge_30s": events["wipe_start"]-events["hold_start"] >= 30_000_000_000,
              "force_rmse_le_0_9N": rmse <= .9, "in_band_ge_95pct": fraction >= .95,
              "peak_le_9N": float(f.max()) <= 9,
              "no_loss_longer_0_1s": all(x["duration_s"] <= .1 for x in low_runs),
              "observed_log_rate_ge_100Hz": hz >= 100}
    phase_stats = {}
    for phase in sorted({x[2] for x in points}):
        values = np.array([x[1] for x in points if x[2] == phase])
        phase_stats[phase] = {"samples": len(values), "minimum_N": float(values.min()), "peak_N": float(values.max())}
    return {"passed": bool(all(checks.values()) and not issues), "checks": checks,
            "issues": sorted(set(issues)), "statistical_window_ns": [start, end],
            "force_rmse_N": rmse, "in_band_fraction": fraction, "full_process_peak_N": float(f.max()),
            "low_force_runs": low_runs, "observed_log_hz": hz, "max_interval_s": float(dt.max()),
            "phase_statistics": phase_stats, "invalid_samples": len(samples)-len(points),
            "scope": "Normal-force numerical criteria only; turn oscillation, trajectory and video need separate review",
            "low_force_duration_method": "left-sample hold, any >20ms gap invalidates result"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    cal = Calibration(read_json(a.calibration))
    result = evaluate(list(rows(a.log)), cal)
    try:
        active = load_active()
        if active.result != cal.result:
            raise ValueError("Not the active calibration")
    except (ValueError, RuntimeError, OSError) as exc:
        result["passed"] = False
        result.setdefault("issues", []).append(str(exc))
    result.update(source_sha256=sha256(a.log), calibration_sha256=sha256(a.calibration))
    out = a.out or new_path("reports", "force_acceptance", ".json")
    write_json(out, result)
    print(out, "PASS" if result["passed"] else "NOT PASSED")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
