"""Reproducible all-pose diagnostic fit, including rejected pose summaries.

Never activates results or silently removes failed poses. Input is the metadata
sidecar emitted by prepare; raw/decoded provenance is checked before fitting.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import CONFIG, HOME, read_json, sha256, utc_now, write_json
from .core import Calibration, Kinematics
from .fit import fit_arrays


def analyze(metadata_path, label):
    if not label or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in label):
        raise ValueError("Use an alphanumeric output label")
    meta = read_json(metadata_path)
    for kind in ("raw", "decoded", "paired"):
        if sha256(meta[f"{kind}_path"]) != meta[f"{kind}_sha256"]:
            raise ValueError(f"{kind} source changed")
    cfg = read_json(CONFIG)
    kin = Kinematics()
    if meta["sensor_config"] != cfg or meta["model_sha256"] != kin.model_hash:
        raise ValueError("Configuration/model changed")
    poses = meta["poses"]
    q = np.array([p["q_mean"] for p in poses])
    observed = np.array([p["wrench_mean"] for p in poses])
    RLS = np.array([kin.link6(x)[:3, :3] @ np.array(cfg["R_link6_sensor"]) for x in q])
    gravity = np.array([R.T @ cfg["gravity_linear_m_s2"] for R in RLS])
    parameters, matrices, stats = fit_arrays(gravity, observed)
    reasons = [f"pose_id={p['pose_id']}: {', '.join(p['rejection_reasons'])}" for p in poses if p["rejection_reasons"]]
    if stats["holdout"]["force_vector_rmse_N"] > .5:
        reasons.append("Held-out force-vector RMSE exceeds provisional 0.5 N calibration budget")
    reasons.extend(["Protocol/installation/joint mapping not independently verified",
                    "No independent no-contact/press/release validation or downstream weighed mass"])
    result = {"schema_version": 1, "calibration_id": label,
              "created_at_utc": utc_now(), "status": "rejected_quality_not_for_control",
              "sensor_config": cfg, "model_sha256": kin.model_hash,
              "joint_mapping": kin.station["joints"], "source_metadata": meta,
              "source_metadata_sha256": sha256(metadata_path), "parameters": parameters,
              "pose_ids": [str(p["pose_id"]) for p in poses], "pose_q_rad": q.tolist(),
              "split_seed": 20261111, "design_matrices": matrices, "statistics": stats,
              "included_pose_count": len(poses), "quality_accepted_pose_count": meta["accepted_poses"],
              "excluded_pose_ids": [], "blocking_findings": reasons,
              "filter": "No force filtering; all pose means retained, including failed quality checks",
              "scope": "Diagnostic parameters only; not an active calibration or force-control acceptance"}
    cal = Calibration(result)
    compensated = [cal.compensate(w, x) for w, x in zip(observed, q)]
    residual = np.array([x["compensated_wrench_sensor"] for x in compensated])
    predicted = observed - residual
    heldout = set(stats["holdout"]["row_indices"])
    table_path = HOME / f"data/reports/{label}_poses.csv"
    with table_path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pose_id", "display_pose_1based", "split", "quality_reasons", "paired_samples",
                         "joint_span_rad", "Fx_N", "Fy_N", "Fz_N", "Tx_Nm", "Ty_Nm", "Tz_Nm",
                         "residual_Fx_N", "residual_Fy_N", "residual_Fz_N",
                         "residual_Tx_Nm", "residual_Ty_Nm", "residual_Tz_Nm",
                         "force_residual_norm_N", "mean_F_press_N"])
        for i, p in enumerate(poses):
            writer.writerow([p["pose_id"], p["pose_id"]+1, "holdout" if i in heldout else "train",
                             "; ".join(p["rejection_reasons"]), p["paired_count"], p["joint_drift_rad"],
                             *observed[i], *residual[i], np.linalg.norm(residual[i,:3]), compensated[i]["F_press_N"]])
    # Compare each pose to its nearest distinct gravity direction; no fitting of
    # alternative rotations, outlier deletion or choice of a better random split.
    comparisons = []
    for i, p in enumerate(poses):
        distance = np.linalg.norm(gravity-gravity[i], axis=1)
        distance[i] = np.inf
        j = int(np.argmin(distance))
        comparisons.append({"pose_1based": p["pose_id"]+1, "nearest_pose_1based": poses[j]["pose_id"]+1,
                            "gravity_vector_difference_m_s2": float(distance[j]),
                            "observed_force_difference_N": float(np.linalg.norm(observed[i,:3]-observed[j,:3])),
                            "predicted_gravity_force_difference_N": float(parameters["mass_kg"]*distance[j])})
    result["nearest_gravity_comparisons"] = comparisons
    result["outputs"] = {"pose_table": str(table_path)}
    artifact = HOME / f"data/calibrations/{label}.json"
    write_json(artifact, result)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(1, len(poses)+1)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for axis, ax in enumerate(axes.flat):
        ax.errorbar(x, observed[:,axis], yerr=[p["wrench_std"][axis] for p in poses],
                    fmt="o", label="Observed mean +/- within-pose std")
        ax.plot(x, predicted[:,axis], "x--", label="Training-fit prediction")
        for idx in heldout:
            ax.axvspan(idx+.7,idx+1.3,color="orange",alpha=.15)
        ax.set_ylabel(["Fx (N)","Fy (N)","Fz (N)","Tx (Nm)","Ty (Nm)","Tz (Nm)"][axis])
        ax.grid(alpha=.3)
    axes[0,0].legend(fontsize=8)
    axes[-1,0].set_xlabel("Pose (1-based); orange = held-out")
    axes[-1,1].set_xlabel("Pose (1-based)")
    fig.suptitle("All 16 poses: diagnostic fit ONLY / not approved")
    fig.tight_layout()
    plot_path = HOME / f"data/reports/{label}_fit.png"
    fig.savefig(plot_path,dpi=160)
    plt.close(fig)
    summary = {"calibration_file":str(artifact), "plot":str(plot_path), "pose_table":str(table_path),
               "parameters":parameters, "train_force_vector_rmse_N":stats["train"]["force_vector_rmse_N"],
               "holdout_force_vector_rmse_N":stats["holdout"]["force_vector_rmse_N"],
               "heldout_poses_1based":[poses[i]["pose_id"]+1 for i in sorted(heldout)],
               "largest_residual_poses_1based":[poses[i]["pose_id"]+1 for i in np.argsort(np.linalg.norm(residual[:,:3],axis=1))[::-1][:4]],
               "blocking_findings":reasons, "status":result["status"]}
    write_json(HOME / f"data/reports/{label}_summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata",type=Path)
    p.add_argument("--label",required=True)
    a=p.parse_args()
    analyze(a.metadata,a.label)
