"""HKVL-56A candidate decoder: supplied scale + existing project bit layout.

Pairing is OBSERVATIONAL: adjacent force then torque within max_pair_interval_s,
same pose, matching byte-0 counters. Counter behavior comes from the user's
candump and live capture, not a manufacturer checksum specification.
"""
from .common import CONFIG, read_json

VERSION = "hkvl56a-observed-sequence-v2"
CONTROL_READY = False


def signed12(value):
    return value - 4096 if value & 0x800 else value


def triplet(data):
    return [signed12((data[0] << 4) | (data[1] >> 4)),
            signed12(((data[1] & 15) << 8) | data[2]),
            signed12((data[3] << 4) | (data[4] >> 4))]


class Decoder:
    def __init__(self):
        cfg = read_json(CONFIG)
        self.pending = None
        self.previous_counter = None
        self.max_interval_ns = int(cfg["protocol"]["max_pair_interval_s"] * 1e9)
        self.force_scale = cfg["protocol"]["force_scale_N_per_count"]
        self.torque_scale = cfg["protocol"]["torque_scale_Nm_per_count"]

    @staticmethod
    def invalid(row, reason):
        return {"timestamp_ns": row["timestamp_ns"], "pose_id": row.get("pose_id"),
                "valid": False, "complete": False, "reason": reason,
                "source_frame_indices": [row["host_frame_index"]],
                "sequence": None, "checksum_ok": None, "frame_loss_count": None}

    def feed(self, row):
        emitted = []
        data = bytes.fromhex(row["data_hex"])
        if row["can_id"] != 0x00A or row["dlc"] != 7 or len(data) < 7:
            if self.pending is not None:
                emitted.append(self.invalid(self.pending, "pair_interrupted"))
                self.pending = None
            return emitted + [self.invalid(row, "wrong_id_flags_or_length")]
        # Header marker is data[1] in existing project; tail data[6]. The latter
        # can also be force payload bits, so header takes precedence.
        if data[1] == 0xAA:
            if self.pending is not None:
                emitted.append(self.invalid(self.pending, "force_replaced_before_torque"))
            self.pending = row
            return emitted
        if data[6] != 0xFF:
            if self.pending is not None:
                emitted.append(self.invalid(self.pending, "unknown_frame_between_pair"))
            self.pending = None
            return emitted + [self.invalid(row, "unknown_frame_marker")]
        head, self.pending = self.pending, None
        if head is None:
            return [self.invalid(row, "orphan_torque")]
        # The host may be descheduled between two recvmsg calls even though
        # both CAN frames arrived at the kernel within the pair interval.
        # Use kernel receive timestamps when both frames carry them; keep
        # host timestamps in the decoded record for the existing log format.
        kernel_head = head.get("kernel_realtime_ns")
        kernel_tail = row.get("kernel_realtime_ns")
        delta = ((kernel_tail-kernel_head)
                 if kernel_head is not None and kernel_tail is not None else
                 row["timestamp_ns"]-head["timestamp_ns"])
        if (not 0 < delta <= self.max_interval_ns or row.get("pose_id") != head.get("pose_id") or
                row["host_frame_index"] != head["host_frame_index"]+1):
            invalid_head = self.invalid(head, "pair_time_pose_or_adjacency_mismatch")
            invalid_head.update(pair_interval_ns=delta,
                                host_pair_interval_ns=row["timestamp_ns"]-head["timestamp_ns"],
                                timing_source=("kernel_receive" if kernel_head is not None and
                                               kernel_tail is not None else "host_receive"),
                                adjacent=(row["host_frame_index"] == head["host_frame_index"]+1),
                                same_pose=(row.get("pose_id") == head.get("pose_id")))
            return [invalid_head, self.invalid(row, "orphan_torque")]
        h = bytes.fromhex(head["data_hex"])
        if h[0] != data[0]:
            return [self.invalid(head, "head_tail_counter_mismatch"), self.invalid(row, "head_tail_counter_mismatch")]
        gap = None if self.previous_counter is None else (h[0]-self.previous_counter-1) % 256
        duplicate = h[0] == self.previous_counter
        self.previous_counter = h[0]
        if duplicate:
            return [self.invalid(row, "duplicate_pair_counter")]
        force = [x*s for x, s in zip(triplet(h[2:7]), self.force_scale)]
        torque = [x*s for x, s in zip(triplet(data[1:6]), self.torque_scale)]
        return [{"timestamp_ns": row["timestamp_ns"], "force_timestamp_ns": head["timestamp_ns"],
                 "pose_id": row.get("pose_id"), "wrench_sensor": force+torque,
                 "valid": True, "complete": True, "pair_interval_ns": delta,
                 "pair_timing_source": ("kernel_receive" if kernel_head is not None and
                                        kernel_tail is not None else "host_receive"),
                 "source_frame_indices": [head["host_frame_index"], row["host_frame_index"]],
                 "raw_data_hex": [head["data_hex"], row["data_hex"]],
                 "sequence": h[0], "observed_counter_gap": gap,
                 "checksum_ok": None, "frame_loss_count": None,
                 "decoder_version": VERSION, "pairing_status": "observed_sequence_unverified"}]

    def finish(self):
        if self.pending is None:
            return []
        row, self.pending = self.pending, None
        return [self.invalid(row, "incomplete_pair_at_end")]
