"""Fit sensor-frame bias, downstream mass and COM with pose-held-out validation."""
import argparse
import csv
from pathlib import Path
import numpy as np

from .common import CONFIG, new_path, read_json, sha256, utc_now, write_json
from .core import Kinematics, rotation, skew, vector


def matrices(gravity):
    force = np.concatenate([np.column_stack((np.eye(3), g)) for g in gravity])
    # r x (m*g) = -skew(g) @ (m*r); fit h=m*r, never divide by tiny mass.
    torque = np.concatenate([np.column_stack((np.eye(3), -skew(g))) for g in gravity])
    return force, torque


def residual_stats(prediction, observed):
    residual = observed - prediction
    return {"axis_rmse": np.sqrt(np.mean(residual**2, axis=0)).tolist(),
            "axis_mean": np.mean(residual, axis=0).tolist(),
            "force_vector_rmse_N": float(np.sqrt(np.mean(np.sum(residual[:, :3]**2, axis=1)))),
            "torque_vector_rmse_Nm": float(np.sqrt(np.mean(np.sum(residual[:, 3:]**2, axis=1)))),
            "residuals": residual.tolist()}


def fit_arrays(gravity, wrench, seed=20261111):
    gravity, wrench = np.asarray(gravity), np.asarray(wrench)
    if len(gravity) < 16 or gravity.shape != (len(gravity), 3) or wrench.shape != (len(gravity), 6):
        raise ValueError("At least 16 distinct static poses required")
    if not np.isfinite(gravity).all() or not np.isfinite(wrench).all():
        raise ValueError("Nonfinite fit input")
    order = np.random.default_rng(seed).permutation(len(gravity))
    holdout = max(3, int(np.ceil(len(gravity)*.2)))
    test, train = order[:holdout], order[holdout:]
    AF, AT = matrices(gravity[train])
    diagnostics = {}
    for name, A, rank in (("force", AF, 4), ("torque", AT, 6)):
        singular = np.linalg.svd(A, compute_uv=False)
        actual_rank = int(np.linalg.matrix_rank(A))
        condition = float(np.linalg.cond(A))
        if actual_rank != rank or condition > 1e4:
            raise ValueError(f"Insufficient gravity-direction diversity: {name}, rank={actual_rank}, cond={condition}")
        diagnostics[name] = {"rank": actual_rank, "condition_number": condition, "singular_values": singular.tolist()}
    bf_m = np.linalg.lstsq(AF, wrench[train, :3].reshape(-1), rcond=None)[0]
    bt_h = np.linalg.lstsq(AT, wrench[train, 3:].reshape(-1), rcond=None)[0]
    mass = float(bf_m[3])
    if mass <= .001 or not np.isfinite(mass):
        raise ValueError("Nonphysical/tiny mass; check axes, units, gravity and protocol")
    parameters = {"mass_kg": mass, "com_sensor_m": (bt_h[3:]/mass).tolist(),
                  "bias_sensor": np.r_[bf_m[:3], bt_h[:3]].tolist()}
    stats = {}
    for label, index in (("train", train), ("holdout", test)):
        F, T = matrices(gravity[index])
        predicted = np.column_stack(((F @ bf_m).reshape(-1, 3), (T @ bt_h).reshape(-1, 3)))
        stats[label] = residual_stats(predicted, wrench[index])
        stats[label]["row_indices"] = index.tolist()
    return parameters, diagnostics, stats


def fit_file(source, out, seed=20261111):
    cfg = read_json(CONFIG)
    kin = Kinematics()
    R6S = rotation(cfg["R_link6_sensor"])
    gL = vector(cfg["gravity_linear_m_s2"], 3, "gravity")
    with Path(source).open(newline="") as stream:
        data = list(csv.DictReader(stream))
    ids = [r["pose_id"] for r in data]
    if len(set(ids)) != len(ids):
        raise ValueError("pose_id must be unique; do not split frames from one pose into train/holdout")
    q = np.array([[float(r[f"q{i}"]) for i in range(1, 7)] for r in data])
    f = np.array([[float(r[name]) for name in ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")] for r in data])
    gravity = np.array([(kin.link6(x)[:3, :3] @ R6S).T @ gL for x in q])
    params, diagnostics, stats = fit_arrays(gravity, f, seed)
    sidecar = Path(str(source)+".meta.json")
    metadata = read_json(sidecar) if sidecar.exists() else None
    if metadata is not None:
        if (metadata["csv_sha256"] != sha256(source) or metadata["sensor_config"] != cfg or
                metadata["model_sha256"] != kin.model_hash or metadata["joint_mapping"] != kin.station["joints"]):
            raise ValueError("Pose means provenance/config/model mismatch")
    result = {"schema_version": 1, "calibration_id": Path(out).stem, "created_at_utc": utc_now(),
              "status": "candidate_not_activated", "sensor_config": cfg,
              "model_sha256": kin.model_hash, "joint_mapping": kin.station["joints"],
              "source_csv": str(Path(source).resolve()), "source_csv_sha256": sha256(source),
              "source_metadata": metadata, "parameters": params, "design_matrices": diagnostics,
              "pose_ids": ids, "pose_q_rad": q.tolist(), "split_seed": seed,
              "statistics": stats, "filter": "none; static pose means only",
              "limitations": ["Fit residual is not calibration certification",
                              "Installation, protocol, known mass, sign and independent no-contact validation required",
                              "Only gravity/bias; excludes inertial and vibration compensation"]}
    write_json(out, result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=20261111)
    a = p.parse_args(argv)
    out = a.out or new_path("calibrations", "ft_payload_fit", ".json")
    result = fit_file(a.csv, out, a.seed)
    print(f"Candidate: {out}\n{result['parameters']}\nHoldout: {result['statistics']['holdout']}")


if __name__ == "__main__":
    main()
