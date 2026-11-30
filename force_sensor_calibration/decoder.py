"""Manufacturer protocol adapter boundary. No guessed six-axis decoder here.

The configured module, located under this package, must implement:
    VERSION: str
    class Decoder:
        def feed(self, raw_can_row) -> list[dict]: ...

Each dict: timestamp_ns (monotonic host frame time), pose_id,
wrench_sensor ([Fx,Fy,Fz,Tx,Ty,Tz] in N/Nm in S), complete=True,
valid=True, source_frame_indices (nonempty), sequence (int or None),
checksum_ok (bool or None), frame_loss_count (int or None).
Do not pair stale halves, invent counters, or apply tare/gravity/filtering here.
Bad frames must produce a valid=False record, not silently disappear.
"""
import importlib
from .common import CONFIG, read_json


def load_decoder(config=None, diagnostic=False):
    config = config or read_json(CONFIG)
    protocol = config["protocol"]
    if not diagnostic and (protocol.get("verified") is not True or not protocol.get("document") or
                           protocol.get("pairing_verified") is not True):
        raise RuntimeError("厂家六轴协议尚未确认：只能采原始帧，不能推测解码或启用补偿控制")
    name = protocol.get("decoder_module")
    if not isinstance(name, str) or not name.startswith("force_sensor_calibration."):
        raise ValueError("Decoder must live inside force_sensor_calibration")
    module = importlib.import_module(name)
    if module.VERSION != protocol["decoder_version"]:
        raise ValueError("Decoder version mismatch")
    if not diagnostic and not getattr(module, "CONTROL_READY", False):
        raise RuntimeError("Current HKVL decoder only has observational pairing; verify captured protocol and implement confirmed pairing before activation")
    return module.Decoder()
