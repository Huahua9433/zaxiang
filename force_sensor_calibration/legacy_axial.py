"""Historical single-axis diagnostic ONLY; not six-axis normal-force calibration.

Kept to preserve the existing demo while a manufacturer protocol is pending.
New applications must use load_active()/compensate_sample(), not this class.
"""
import select
import socket
import struct
import time
import numpy as np

class ForceCAN:
    """Port of project's ForceSensorReader 12-bit force frame, standard ID 0x00A."""
    def __init__(self, interface):
        self.sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((interface,))
        self.fz = None
        self.last = 0.
        self.count = 0

    def update(self):
        for _ in range(100):
            if not select.select([self.sock], [], [], 0)[0]:
                break
            frame = self.sock.recv(16)
            if len(frame) != 16:
                continue
            can_id, length, data = struct.unpack("=IB3x8s", frame)
            if (can_id & 0x1FFFFFFF) != 0x00A or length != 7:
                continue
            d = data[:7]
            if d[1] != 0xAA:
                continue
            raw = (d[5] << 4) | (d[6] >> 4)
            if raw & 0x800:
                raw -= 0x1000
            self.fz = raw * .050031
            self.last = time.monotonic()
            self.count += 1

    def fresh(self, max_age=.20):
        self.update()
        if self.fz is None or time.monotonic() - self.last > max_age:
            raise RuntimeError("CAN force feedback missing/stale")
        return self.fz

    def zero(self):
        values = []
        start_count = self.count
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            self.update()
            if self.count > start_count:
                values.append(self.fz)
                start_count = self.count
            time.sleep(.01)
        if len(values) < 15 or np.std(values) > .65:
            raise RuntimeError(f"CAN zero unstable/too few frames: {len(values)}")
        return float(np.median(values))

    def close(self):
        self.sock.close()

