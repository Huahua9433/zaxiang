"""Merge pose means with explicit exclusions and preserve both raw provenances."""
import argparse
import copy
import csv
from pathlib import Path
import numpy as np
from .common import HOME, read_json, sha256, write_json
from .core import Calibration
from .fit import fit_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("supplement", type=Path)
    parser.add_argument("--exclude-original", nargs="+", type=int, required=True, help="Zero-based pose IDs")
    parser.add_argument("--label", required=True)
    a = parser.parse_args()
    if not a.label or any(x not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for x in a.label):
        raise ValueError("Invalid label")
    sources = [read_json(a.original), read_json(a.supplement)]
    for source in sources:
        for key in ("raw", "decoded", "paired"):
            if sha256(source[key+"_path"]) != source[key+"_sha256"]:
                raise ValueError("Input hash mismatch: "+key)
    for key in ("sensor_config", "model_sha256", "joint_mapping"):
        if sources[0][key] != sources[1][key]:
            raise ValueError("Incompatible sessions: "+key)
    if not set(a.exclude_original) <= {p["pose_id"] for p in sources[0]["poses"]}:
        raise ValueError("Unknown exclusion ID")
    poses = []
    for session, source in enumerate(sources):
        for original in source["poses"]:
            if session == 0 and original["pose_id"] in a.exclude_original:
                continue
            p = copy.deepcopy(original)
            p.update(pose_id=len(poses), source_session=session,
                     source_pose_id=original["pose_id"], source_raw_sha256=source["raw_sha256"])
            poses.append(p)
    csv_path = HOME / f"data/poses/{a.label}.csv"
    with csv_path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pose_id", *[f"q{i}" for i in range(1,7)], "Fx", "Fy", "Fz", "Tx", "Ty", "Tz"])
        for p in poses:
            writer.writerow([p["pose_id"], *p["q_mean"], *p["wrench_mean"]])
    metadata = {"schema_version":2, "source_sessions":sources, "diagnostic_only":True,
                "csv_sha256":sha256(csv_path), "poses":poses,
                "excluded_original_pose_ids":a.exclude_original,
                "exclusion_reason":"Suspected downstream support/contact, discussed with user; original raw preserved",
                "included_pose_count":len(poses),
                "quality_accepted_pose_count":sum(not p["rejection_reasons"] for p in poses),
                **{key:sources[0][key] for key in ("sensor_config","model_sha256","joint_mapping")}}
    write_json(str(csv_path)+".meta.json", metadata)
    out = HOME / f"data/calibrations/{a.label}.json"
    fit = fit_file(csv_path,out)
    cal = Calibration(fit)
    residuals = np.array([cal.compensate(p["wrench_mean"],p["q_mean"])["compensated_wrench_sensor"] for p in poses])
    for split, s in fit["statistics"].items():
        np.testing.assert_allclose(residuals[s["row_indices"]],s["residuals"],atol=1e-12)
    gravity = np.array([(cal.kinematics.link6(p["q_mean"])[:3,:3]@cal.R6S).T@cal.gL for p in poses])
    old = gravity[[p["source_session"]==0 for p in poses]]
    supplement_angles = [float(np.degrees(np.arccos(np.clip(np.max(old@g)/np.dot(cal.gL,cal.gL),-1,1))))
                         for p,g in zip(poses,gravity) if p["source_session"]==1]
    table = HOME / f"data/reports/{a.label}_residuals.csv"
    heldout = set(fit["statistics"]["holdout"]["row_indices"])
    with table.open("x",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["merged_pose_id","source_session","source_pose_id","split","quality_flags",
                         "res_Fx_N","res_Fy_N","res_Fz_N","res_Tx_Nm","res_Ty_Nm","res_Tz_Nm","force_norm_N"])
        for i,p in enumerate(poses):
            writer.writerow([i,p["source_session"],p["source_pose_id"],"holdout" if i in heldout else "train",
                             ";".join(p["rejection_reasons"]),*residuals[i],np.linalg.norm(residuals[i,:3])])
    summary={"status":"candidate_not_activated", "calibration":str(out), "poses_csv":str(csv_path),
             "residuals_csv":str(table),"parameters":fit["parameters"],
             "statistics":fit["statistics"],"supplement_nearest_previous_gravity_angle_deg":supplement_angles,
             "heldout_sources":[{"session":poses[i]["source_session"],"pose_1based":poses[i]["source_pose_id"]+1} for i in sorted(heldout)],
             "remaining_quality_flags":[{"merged_pose_id":p["pose_id"],"source_session":p["source_session"],
                                         "source_pose_id":p["source_pose_id"],"reasons":p["rejection_reasons"]}
                                        for p in poses if p["rejection_reasons"]],
             "limitations":["Observed protocol only; installation/joint mapping/sign pending",
                            "No weighed mass or independent no-contact/press-release verification",
                            "Three new gravity directions repeat previous directions closely"]}
    write_json(HOME/f"data/reports/{a.label}_summary.json",summary)
    print(out)
    for name,s in fit["statistics"].items():
        print(name,"force vector RMSE N",s["force_vector_rmse_N"],"torque vector RMSE Nm",s["torque_vector_rmse_Nm"])
    print("Parameters",fit["parameters"])


if __name__ == "__main__":
    main()
