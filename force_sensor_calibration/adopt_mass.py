"""Adopt an explicit mass and refit consistent bias/COM on the original training set."""
import argparse
import copy
import os
from pathlib import Path
import numpy as np
from .common import HOME, read_json, sha256, utc_now, write_json, new_path
from .core import Calibration
from .fit import matrices, residual_stats


def adopt(source, mass, out):
    if not np.isfinite(mass) or mass <= .001:
        raise ValueError("Require finite positive mass above 1 g")
    original = read_json(source)
    cal = Calibration(original)
    poses = original["source_metadata"]["poses"]
    wrench = np.array([p["wrench_mean"] for p in poses])
    gravity = np.array([(cal.kinematics.link6(p["q_mean"])[:3,:3] @ cal.R6S).T @ cal.gL for p in poses])
    train = original["statistics"]["train"]["row_indices"]
    bias_force = np.mean(wrench[train,:3] - mass*gravity[train],axis=0)
    _, T = matrices(gravity[train])
    torque_fit = np.linalg.lstsq(T, wrench[train,3:].reshape(-1),rcond=None)[0]
    result = copy.deepcopy(original)
    result.update(calibration_id=Path(out).stem,created_at_utc=utc_now(),
                  status="user_adopted_mass_unvalidated",
                  parent_calibration_path=str(Path(source).resolve()),parent_calibration_sha256=sha256(source),
                  mass_basis={"type":"user_specified_not_weighed","mass_kg":mass,
                              "original_estimate_kg":cal.mass,
                              "reason":f"Installed downstream assembly cannot be weighed; user explicitly adopted {mass*1000:g} g"},
                  fitting_method="Fixed mass; refit force bias and torque bias/COM on original training poses only; unchanged held-out set")
    result["parameters"]={"mass_kg":mass,"com_sensor_m":(torque_fit[3:]/mass).tolist(),
                          "bias_sensor":np.r_[bias_force,torque_fit[:3]].tolist()}
    newcal = Calibration(result)
    corrected=np.array([newcal.compensate(w,p["q_mean"])["compensated_wrench_sensor"] for w,p in zip(wrench,poses)])
    for label,stat in original["statistics"].items():
        index=stat["row_indices"]
        result["statistics"][label]={**residual_stats(wrench[index]-corrected[index],wrench[index]),"row_indices":index}
    write_json(out,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--mass-kg",type=float,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--select",action="store_true",help="Select for load_compensation(); not validated load_active()")
    a=p.parse_args()
    out=a.out.resolve()
    if not out.is_relative_to(HOME / "data/calibrations"):
        raise ValueError("Save adopted compensation in data/calibrations")
    result=adopt(a.source,a.mass_kg,out)
    if a.select:
        pointer=HOME/"config/compensation.json"
        if pointer.exists():
            write_json(new_path("calibrations","previous_compensation",".json"),read_json(pointer))
        temporary=HOME/"config/compensation.pending.json"
        write_json(temporary,{"path":str(out.relative_to(HOME)),"sha256":sha256(out),
                              "mass_basis":result["mass_basis"],"selected_at_utc":utc_now(),
                              "validation_status":"not_independently_validated"})
        os.replace(temporary,pointer)
    print(out)
    print(result["parameters"])
    print("Heldout force vector RMSE N:",result["statistics"]["holdout"]["force_vector_rmse_N"])


if __name__ == "__main__":
    main()
