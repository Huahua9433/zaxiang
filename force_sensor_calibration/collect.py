"""Interactive, no-enable collection of raw classic CAN and arm feedback."""
import argparse
import fcntl
import json
import socket
import struct
import sys
import threading
import time

import numpy as np

from .common import CONFIG, ROOT, new_path, read_json, sha256, utc_now
from .core import Kinematics, vector


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--can", default="can0")
    parser.add_argument("--can-only", action="store_true", help="No serial access; raw communication inspection only")
    parser.add_argument("--purpose", choices=["calibration", "no_contact", "press", "release"], default="calibration")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if not 1 <= args.poses <= 100 or not 0.1 <= args.seconds <= 60:
        parser.error("poses 1..100, seconds 0.1..60")
    cfg = read_json(CONFIG)
    kin = Kinematics()
    output = args.output or new_path("raw", "ft_raw", ".jsonl")
    from pathlib import Path
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    arm, sock = None, None
    stop = threading.Event()
    write_lock = threading.Lock()
    state = {"pose_id": None, "frames": 0, "errors": []}
    worker = None
    # Advisory lock prevents two instances of this collector. It cannot lock out
    # unrelated scripts: the operator must stop other serial consumers first.
    with open("/tmp/b601_ft_collection.lock", "w") as lock, output.open("x", encoding="utf-8") as stream:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def emit(event, **values):
            with write_lock:
                row = {"event": event, "timestamp_ns": time.monotonic_ns(),
                       "pose_id": state["pose_id"], **values}
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()

        def can_loop():
            try:
                while not stop.is_set():
                    try:
                        packet, ancillary, flags, _ = sock.recvmsg(16, 128)
                    except socket.timeout:
                        continue
                    if len(packet) != 16 or flags & socket.MSG_TRUNC:
                        emit("malformed_can", packet_hex=packet.hex(), flags=flags)
                        continue
                    can_id, dlc, data = struct.unpack("=IB3x8s", packet)
                    drops = None
                    for level, kind, value in ancillary:
                        if level == socket.SOL_SOCKET and kind == 40 and len(value) >= 4:
                            drops = struct.unpack("=I", value[:4])[0]
                    state["frames"] += 1
                    emit("can", host_frame_index=state["frames"], can_id=can_id,
                         dlc=dlc, data_hex=data.hex(), packet_hex=packet.hex(),
                         socket_drop_count=drops, device_timestamp_ns=None,
                         timestamp_basis="host_recv_monotonic_not_device_acquisition")
            except Exception as exc:
                state["errors"].append(repr(exc))
                stop.set()

        try:
            emit("session", utc=utc_now(), sensor_config=cfg, sensor_config_sha256=sha256(CONFIG),
                 model_sha256=kin.model_hash, joint_mapping=kin.station["joints"],
                 can_interface=args.can, poses=args.poses, seconds=args.seconds,
                 can_only=args.can_only, feedback_freshness="unverified_sdk_cache",
                 filter="none", no_enable=True, purpose=args.purpose)
            sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            # Match arbitration ID like candump. CAN_ERR_FLAG must NOT be added
            # to the normal filter mask: Linux treats error reception separately.
            # Preserve frame flags in raw logs; decoder rejects nonstandard/RTR.
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                            struct.pack("=II", cfg["can_id"], 0x7FF))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024*1024)
            sock.setsockopt(socket.SOL_SOCKET, 40, 1)  # Linux SO_RXQ_OVFL
            sock.bind((args.can,))
            sock.settimeout(.1)
            if not args.can_only:
                sys.path.insert(0, str(ROOT / "third_party/reBotArm_control_py"))
                from reBotArm_control_py.actuator import RobotArm
                arm = RobotArm(str(ROOT / "third_party/reBotArm_control_py/config/arm_local.yaml"))
                if arm.joint_names != kin.names or arm._channel != "/dev/ttyACM0":
                    raise RuntimeError("Unexpected arm device/order")
            worker = threading.Thread(target=can_loop, daemon=True)
            worker.start()
            print(f"原始记录: {output}\n不使能、不下发运动目标。支撑失能机械臂。用途={args.purpose}；仅 press 为已知方向轻压，其余必须无接触。", flush=True)
            for pose_id in range(args.poses):
                if not args.can_only:
                    input(f"姿态 {pose_id+1}/{args.poses}: 按用途摆稳，按 Enter 采集；Ctrl+C 结束。")
                state["pose_id"] = pose_id
                emit("pose_start")
                qs, qtimes = [], []
                frame_start = state["frames"]
                started = time.monotonic()
                while time.monotonic() - started < args.seconds:
                    if state["errors"]:
                        raise RuntimeError(state["errors"])
                    if arm is not None:
                        requested = time.monotonic_ns()
                        for name in kin.names:
                            arm._motor_map[name].request_feedback()
                        time.sleep(.015)
                        for controller in arm._ctrl_map.values():
                            controller.poll_feedback_once()
                        states = [arm._motor_map[n].get_state() for n in kin.names]
                        if any(s is None for s in states):
                            raise RuntimeError("Missing motor feedback")
                        q = vector([s.pos for s in states], 6, "feedback")
                        status = [s.status_code for s in states]
                        if status != [0]*6:
                            raise RuntimeError("Collection requires all motors already disabled; no state-changing command was sent")
                        kin.link6(q)
                        qs.append(q)
                        qtimes.append(time.monotonic_ns())
                        emit("joint", q_rad=q.tolist(), status_codes=status,
                             request_timestamp_ns=requested, timestamp_ns=qtimes[-1],
                             device_timestamp_ns=None, feedback_freshness="unverified_sdk_cache")
                    else:
                        time.sleep(.01)
                drift = float(np.max(np.ptp(qs, axis=0))) if qs else None
                frames = state["frames"] - frame_start
                acceptable = len(qs) >= 2 and frames > 0
                emit("pose_end", joint_drift_rad=drift, joint_samples=len(qs), can_frames=frames,
                     observed_joint_hz=(len(qtimes)-1)/((qtimes[-1]-qtimes[0])/1e9) if len(qtimes)>1 else None,
                     static_window_usable=acceptable,
                     note="No device freshness guarantee; joint drift is recorded only, not a rejection criterion")
                print(f"姿态 {pose_id}: frames={frames}, q={len(qs)}, drift={drift}, usable={acceptable}", flush=True)
                state["pose_id"] = None
            stop.set()
            worker.join(timeout=1)
            if state["errors"]:
                raise RuntimeError(state["errors"])
            emit("session_end", completed=True, can_frames=state["frames"],
                 data_present=state["frames"] > 0)
        except BaseException as exc:
            emit("session_error", error=repr(exc), completed=False)
            raise
        finally:
            stop.set()
            if worker is not None:
                worker.join(timeout=1)
            if sock is not None:
                sock.close()
            if arm is not None:
                # RobotArm.disconnect() sends disable: intentionally do not call it.
                for controller in arm._ctrl_map.values():
                    controller.close()


if __name__ == "__main__":
    main()
