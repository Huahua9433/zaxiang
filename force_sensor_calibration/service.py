"""Single downstream data API, accepting verified paired measurements.

This class does not command the arm, silently tare, or filter acceptance data.
The manufacturer adapter feeds it complete SI samples; future controllers use
the returned F_press_N and record the same output for evaluation.
"""
import json
import time
from .common import new_path
from .core import load_active, compensate_sample


class ForceDataSource:
    def __init__(self):
        self.calibration = load_active()
        self.path = new_path("raw", "ft_online", ".jsonl")
        self.stream = self.path.open("x")
        self.previous_timestamp_ns = None
        self._write({"event": "online_session", "timestamp_ns": time.monotonic_ns(),
                     "calibration": self.calibration.result, "filter": "none"})

    def _write(self, row):
        self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        self.stream.flush()

    def process(self, sample, now_ns=None):
        """Return normal force only after strict completeness/freshness checks.

        Caller must supply raw_data_hex/source_frame_indices, protocol status,
        verified joint freshness and a shared monotonic timestamp domain.
        Invalid samples are logged and raised, never replaced by last-good data.
        """
        try:
            if sample.get("feedback_freshness") != "verified":
                raise ValueError("Device feedback freshness is not verified")
            if not sample.get("source_frame_indices") or not sample.get("raw_data_hex"):
                raise ValueError("Preserve raw CAN evidence in each sample")
            if sample.get("pairing_status") != "verified":
                raise ValueError("Unverified frame pairing")
            if sample.get("frame_loss_count") is None or sample["frame_loss_count"] > 0:
                raise ValueError("Unknown/lost device frames")
            if self.previous_timestamp_ns is not None and sample["timestamp_ns"] <= self.previous_timestamp_ns:
                raise ValueError("Repeated/out-of-order force sample")
            result = compensate_sample(self.calibration, sample, now_ns or time.monotonic_ns())
            self.previous_timestamp_ns = sample["timestamp_ns"]
            self._write({**result, "event": "sample"})
            return result
        except (ValueError, KeyError, TypeError) as exc:
            # repr safely retains even malformed/nonfinite caller data.
            self._write({"event": "invalid_sample", "timestamp_ns": time.monotonic_ns(),
                         "input_repr": repr(sample), "reason": str(exc)})
            raise

    def record_event(self, event, **fields):
        self._write({**fields, "event": event, "timestamp_ns": time.monotonic_ns()})

    def close(self):
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
