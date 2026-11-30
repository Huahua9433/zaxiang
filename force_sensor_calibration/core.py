"""Sensor-frame load model and glass-normal force. SI units throughout."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .common import CONFIG, HOME, ROOT, read_json, sha256


def vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name}: require {size} finite numbers")
    return result


def rotation(value):
    result = np.asarray(value, dtype=float)
    if (result.shape != (3, 3) or not np.isfinite(result).all() or
            not np.allclose(result.T @ result, np.eye(3), atol=1e-8) or
            not np.isclose(np.linalg.det(result), 1, atol=1e-8)):
        raise ValueError("R_link6_sensor must be a proper rotation")
    return result


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


class Kinematics:
    """URDF linear_Link -> link6, with configured feedback sign/offset mapping.

    Deliberately independent of tool TCP and the hardware SDK.
    """
    def __init__(self, station=None):
        self.station_path = Path(station or ROOT / "config/fixed_glass_station.yaml")
        self.station = read_json(self.station_path)  # existing station is JSON-compatible YAML
        c = self.station
        self.names = [f"joint{i}" for i in range(1, 7)]
        if [j["name"] for j in c["joints"]] != self.names or c["model"]["reference_frame"] != "linear_Link":
            raise ValueError("Unexpected joint order/reference frame")
        self.model_path = ROOT / c["model"]["path"]
        self.model_hash = sha256(self.model_path)
        if self.model_hash != c["model"]["sha256"]:
            raise ValueError("URDF hash mismatch")
        self.sign = np.array([j["mapping"]["sign"] for j in c["joints"]])
        self.offset = vector([j["mapping"]["offset_rad"] for j in c["joints"]], 6, "offset")
        if not np.isin(self.sign, [-1, 1]).all():
            raise ValueError("Invalid joint mapping")
        joints = {j.find("child").get("link"): j for j in ET.parse(self.model_path).getroot().findall("joint")}
        chain, seen, link = [], set(), "link6"
        while link != "linear_Link":
            if link in seen or link not in joints:
                raise ValueError("Broken URDF chain")
            seen.add(link)
            j = joints[link]
            chain.append(j)
            link = j.find("parent").get("link")
        self.chain = list(reversed(chain))
        if [j.get("name") for j in self.chain if j.get("type") != "fixed"] != self.names:
            raise ValueError("Expected exactly six arm joints")

    def link6(self, q_feedback):
        q = vector(q_feedback, 6, "q") * self.sign + self.offset
        T = np.eye(4)
        for j in self.chain:
            origin = j.find("origin")
            A = np.eye(4)
            if origin is not None:
                A[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                A[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
            if j.get("type") != "fixed":
                value = q[self.names.index(j.get("name"))]
                limit = j.find("limit")
                if limit is not None and not float(limit.get("lower")) <= value <= float(limit.get("upper")):
                    raise ValueError(f"{j.get('name')}: feedback outside URDF limits")
                axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                axis /= np.linalg.norm(axis)
                B = np.eye(4)
                if j.get("type") == "revolute":
                    B[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                elif j.get("type") == "prismatic":
                    B[:3, 3] = axis * value
                else:
                    raise ValueError("Unsupported joint type")
                A = A @ B
            T = T @ A
        return T


class Calibration:
    def __init__(self, result, kinematics=None):
        self.result = result
        self.kinematics = kinematics or Kinematics()
        if result["model_sha256"] != self.kinematics.model_hash:
            raise ValueError("Calibration/model mismatch")
        if result["joint_mapping"] != self.kinematics.station["joints"]:
            raise ValueError("Calibration/joint mapping mismatch")
        self.config = result["sensor_config"]
        self.R6S = rotation(self.config["R_link6_sensor"])
        self.gL = vector(self.config["gravity_linear_m_s2"], 3, "gravity")
        self.normal = vector(self.config["press_direction_linear"], 3, "press direction")
        if not np.isclose(np.linalg.norm(self.normal), 1):
            raise ValueError("Press direction must have unit length")
        p = result["parameters"]
        self.mass = float(p["mass_kg"])
        if not np.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Mass must be positive")
        self.com = vector(p["com_sensor_m"], 3, "COM")
        self.bias = vector(p["bias_sensor"], 6, "bias")

    def compensate(self, wrench_sensor, q_feedback, tcp_link6_m=None):
        raw = vector(wrench_sensor, 6, "wrench_sensor")
        T = self.kinematics.link6(q_feedback)
        RLS = T[:3, :3] @ self.R6S
        fg = self.mass * (RLS.T @ self.gL)
        gravity = np.r_[fg, np.cross(self.com, fg)]
        corrected = raw - self.bias - gravity
        fL = RLS @ corrected[:3]
        result = {"raw_wrench_sensor": raw.tolist(), "gravity_wrench_sensor": gravity.tolist(),
                  "compensated_wrench_sensor": corrected.tolist(), "force_linear_N": fL.tolist(),
                  "torque_at_sensor_linear_Nm": (RLS @ corrected[3:]).tolist(),
                  "F_press_N": float(-self.normal @ fL), "R_linear_sensor": RLS.tolist(),
                  "q_rad": vector(q_feedback, 6, "q").tolist(), "filter": "none"}
        if tcp_link6_m is not None:
            origin = self.config.get("origin_link6_m")
            if origin is None:
                raise ValueError("TCP torque requires measured sensor origin")
            lever = T[:3, :3] @ (vector(tcp_link6_m, 3, "TCP") - vector(origin, 3, "sensor origin"))
            result["torque_at_tcp_linear_Nm"] = (RLS @ corrected[3:] - np.cross(lever, fL)).tolist()
        return result


def compensate_sample(calibration, sample, now_ns=None):
    """Unified per-frame API; require complete, valid, timestamp-paired SI data.

    q_timestamp_ns is host feedback observation time unless a verified device
    timestamp adapter is used. This API does not turn cached state into fresh data.
    """
    if sample.get("valid") is not True or sample.get("complete") is not True:
        raise ValueError("Incomplete/invalid six-axis sample")
    ts, qt = int(sample["timestamp_ns"]), int(sample["q_timestamp_ns"])
    if ts <= 0 or qt <= 0:
        raise ValueError("Invalid monotonic timestamp")
    skew_s = abs(ts - qt) / 1e9
    if skew_s > calibration.config["max_pair_skew_s"]:
        raise ValueError("Force/feedback time skew exceeded")
    if now_ns is not None:
        for value in (ts, qt):
            if not 0 <= (now_ns-value)/1e9 <= calibration.config["max_live_age_s"]:
                raise ValueError("Stale/future sample")
    result = calibration.compensate(sample["wrench_sensor"], sample["q_rad"])
    return {**sample, **result, "pair_skew_s": skew_s,
            "calibration_id": calibration.result["calibration_id"]}


def load_compensation():
    """Load the explicitly adopted compensation, without claiming validation.

    Suitable for compensation/replay. Does not start hardware or turn the
    chosen mass into a measured mass or a force-control acceptance result.
    """
    pointer = read_json(HOME / "config/compensation.json")
    path = (HOME / pointer["path"]).resolve()
    if not path.is_relative_to(HOME / "data/calibrations") or sha256(path) != pointer["sha256"]:
        raise ValueError("Adopted compensation path/hash mismatch")
    data = read_json(path)
    if data["sensor_config"] != read_json(CONFIG):
        raise ValueError("Sensor/tool configuration changed")
    if data.get("status") != "user_adopted_mass_unvalidated":
        raise ValueError("Unexpected adopted compensation status")
    return Calibration(data)


def load_active():
    """Fail closed until a separately validated calibration is activated."""
    pointer = HOME / "config/active.json"
    if not pointer.exists():
        raise RuntimeError("No validated calibration; run collection, fit and independent verification first")
    active = read_json(pointer)
    path = (HOME / active["path"]).resolve()
    if not path.is_relative_to(HOME / "data/calibrations") or sha256(path) != active["sha256"]:
        raise ValueError("Invalid active calibration path/hash")
    report = (HOME / active["validation_path"]).resolve()
    if not report.is_relative_to(HOME / "data/validation") or sha256(report) != active["validation_sha256"]:
        raise ValueError("Validation report mismatch")
    validation = read_json(report)
    if validation.get("passed") is not True or validation.get("calibration_sha256") != active["sha256"]:
        raise ValueError("Calibration has no passing independent validation")
    data = read_json(path)
    if data["sensor_config"] != read_json(CONFIG):
        raise ValueError("Sensor/tool configuration changed; repeat calibration")
    for field in ("installation_rotation_verified", "reaction_sign_verified", "joint_mapping_verified"):
        if data["sensor_config"].get(field) is not True:
            raise ValueError(f"Missing field verification: {field}")
    if data["sensor_config"]["protocol"].get("verified") is not True:
        raise ValueError("Protocol not verified")
    from .decoder import load_decoder
    load_decoder(data["sensor_config"])
    return Calibration(data)
