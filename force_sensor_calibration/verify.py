"""Independent static zero and press/release sign checks; never certifies force control."""
import argparse
import csv
import json
import os
from pathlib import Path
import numpy as np

from .common import CONFIG, HOME, new_path, read_json, sha256, utc_now, write_json
from .core import Calibration
from .decoder import load_decoder


def check_dataset(csv_path, purpose, calibration):
    meta = read_json(str(csv_path)+".meta.json")
    if meta["purpose"] != purpose or meta["csv_sha256"] != sha256(csv_path):
        raise ValueError("Wrong validation purpose or modified CSV")
    if meta["sensor_config"] != calibration.config or meta["model_sha256"] != calibration.kinematics.model_hash:
        raise ValueError("Validation configuration/model mismatch")
    source = calibration.result.get("source_metadata")
    if meta.get("diagnostic_only") or (source and source.get("diagnostic_only")):
        raise ValueError("Diagnostic pairing data cannot activate a calibration")
    if source is None or meta["raw_sha256"] == source["raw_sha256"]:
        raise ValueError("Independent raw validation session required")
    if meta["accepted_poses"] != len(meta["poses"]) or any(p["rejection_reasons"] for p in meta["poses"]):
        raise ValueError("Invalid validation pose(s); recollect, do not discard failures")
    if any(p["observed_duration_s"] < 2.9 for p in meta["poses"]):
        raise ValueError("Validation requires approximately 3 seconds per pose")
    with Path(csv_path).open(newline="") as stream:
        data = list(csv.DictReader(stream))
    required = 3 if purpose == "no_contact" else 1
    if len(data) < required:
        raise ValueError(f"{purpose}: at least {required} poses")
    pressures = []
    for r in data:
        q = np.array([float(r[f"q{i}"]) for i in range(1, 7)])
        f = np.array([float(r[n]) for n in ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")])
        pressures.append(calibration.compensate(f, q)["F_press_N"])
        if purpose == "no_contact":
            # Exclude gravity directions too close to any training/holdout pose.
            g = (calibration.kinematics.link6(q)[:3, :3] @ calibration.R6S).T @ calibration.gL
            old = [(calibration.kinematics.link6(x)[:3, :3] @ calibration.R6S).T @ calibration.gL
                   for x in calibration.result["pose_q_rad"]]
            if min(np.linalg.norm(g-x) for x in old) < .5:
                raise ValueError("No-contact validation repeats a fitted gravity direction")
    noise_bound = max(float(np.linalg.norm(p["wrench_std"][:3])) for p in meta["poses"])
    return {"csv": str(Path(csv_path).resolve()), "csv_sha256": sha256(csv_path),
            "raw_sha256": meta["raw_sha256"], "mean_press_N_per_pose": pressures,
            "force_noise_vector_std_upper_bound_N": noise_bound}


def verify(calibration_path, no_contact, press, release, out):
    calibration = Calibration(read_json(calibration_path))
    cfg = calibration.config
    if cfg != read_json(CONFIG):
        raise ValueError("Current sensor configuration changed")
    for key in ("installation_rotation_verified", "reaction_sign_verified", "joint_mapping_verified"):
        if cfg.get(key) is not True:
            raise ValueError(f"Field verification required: {key}")
    for key in ("sensor_model", "sensor_serial", "firmware", "tool_assembly_id"):
        if not cfg.get(key):
            raise ValueError(f"Missing identity: {key}")
    load_decoder(cfg)  # Verified manufacturer adapter must actually be installed.
    measured_mass = cfg.get("measured_downstream_mass_kg")
    if measured_mass is None or not np.isfinite(measured_mass) or measured_mass <= 0:
        raise ValueError("Weigh downstream assembly before validation")
    datasets = {purpose: check_dataset(path, purpose, calibration) for purpose, path in
                (("no_contact", no_contact), ("press", press), ("release", release))}
    if len({d["raw_sha256"] for d in datasets.values()}) != 3:
        raise ValueError("Use separate zero, press and release sessions")
    checks = {
        "mass_within_20_percent": abs(calibration.mass-measured_mass)/measured_mass <= .2,
        "com_within_0_5m": np.linalg.norm(calibration.com) <= .5,
        "holdout_force_vector_rmse_le_0_5N": calibration.result["statistics"]["holdout"]["force_vector_rmse_N"] <= .5,
        "no_contact_mean_abs_le_0_3N": max(abs(x) for x in datasets["no_contact"]["mean_press_N_per_pose"]) <= .3,
        "release_mean_abs_le_0_3N": max(abs(x) for x in datasets["release"]["mean_press_N_per_pose"]) <= .3,
        "noise_bound_le_0_3N": max(d["force_noise_vector_std_upper_bound_N"] for d in datasets.values()) <= .3,
        "known_press_direction_positive_1_to_9N": all(1 <= x <= 9 for x in datasets["press"]["mean_press_N_per_pose"])}
    report = {"created_at_utc": utc_now(), "calibration_sha256": sha256(calibration_path),
              "checks": {k: bool(v) for k, v in checks.items()}, "datasets": datasets,
              "passed": bool(all(checks.values())),
              "scope": "Static compensation/sign only, provisional engineering error budget; not six-axis metrology or 6N control acceptance"}
    write_json(out, report)
    return report


def activate(calibration_path, report_path):
    calibration_path, report_path = Path(calibration_path).resolve(), Path(report_path).resolve()
    if not calibration_path.is_relative_to(HOME / "data/calibrations") or not report_path.is_relative_to(HOME / "data/validation"):
        raise ValueError("Keep calibration and validation inside force_sensor_calibration/data")
    report = read_json(report_path)
    if report.get("passed") is not True or report["calibration_sha256"] != sha256(calibration_path):
        raise ValueError("Matching passing validation required")
    # Re-evaluate the datasets, do not trust an edited passed flag.
    temporary_report = new_path("validation", "activation_recheck", ".json")
    paths = [report["datasets"][p]["csv"] for p in ("no_contact", "press", "release")]
    refreshed = verify(calibration_path, *paths, temporary_report)
    if not refreshed["passed"]:
        raise ValueError("Validation recheck failed")
    pointer = {"path": str(calibration_path.relative_to(HOME)), "sha256": sha256(calibration_path),
               "validation_path": str(temporary_report.relative_to(HOME)), "validation_sha256": sha256(temporary_report),
               "activated_at_utc": utc_now()}
    active = HOME / "config/active.json"
    if active.exists():
        write_json(new_path("calibrations", "previous_active", ".json"), read_json(active))
    temp = HOME / "config/active.pending.json"
    write_json(temp, pointer)
    os.replace(temp, active)
    print(f"Activated {calibration_path}; existing control programs are not started")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--no-contact", type=Path, required=True)
    p.add_argument("--press", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    out = a.out or new_path("validation", "ft_validation", ".json")
    report = verify(a.calibration, a.no_contact, a.press, a.release, out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(out)
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
