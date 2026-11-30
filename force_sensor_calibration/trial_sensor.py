"""Read-only streaming six-axis source for the explicitly experimental hold demo.

Uses adopted parameters/observed protocol, preserving unverified status instead
of changing load_active() or pretending motor-cache observations are new frames.
"""
import copy
import json
import socket
import struct
import threading
import time
from pathlib import Path
import numpy as np
from .hkvl56a import Decoder


class TrialLog:
    def __init__(self,path):
        self.path=Path(path)
        self.stream=self.path.open("x")
        self.lock=threading.Lock()

    def write(self,event,**fields):
        with self.lock:
            row={"event":event,"timestamp_ns":time.monotonic_ns(),**fields}
            self.stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            self.stream.flush()

    def close(self):
        self.stream.close()


class TrialSensor:
    def __init__(self,interface,calibration,log):
        self.cal=calibration;self.log=log;self.decoder=Decoder()
        self.lock=threading.Lock();self.stop=threading.Event()
        self.context=None;self.latest=None;self.error=None
        self.count=0;self.armed=False;self.thread=None
        self.contact_ns=None;self.low_since=None;self.max_force=-float('inf')
        self.sock=socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
        try:
            self.sock.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,struct.pack('=II',10,0x7FF))
            self.sock.setsockopt(socket.SOL_SOCKET,35,1)  # Linux SO_TIMESTAMPNS (kernel reception, not device clock)
            self.sock.setsockopt(socket.SOL_SOCKET,40,1)  # SO_RXQ_OVFL
            self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
            self.sock.bind((interface,));self.sock.settimeout(.02)
        except BaseException:
            self.sock.close();raise

    def set_context(self,**fields):
        with self.lock:
            self.context=copy.deepcopy(fields)

    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def arm_checks(self):
        with self.lock:
            self.armed=True

    def disarm_checks(self):
        with self.lock:self.armed=False

    def latch(self,message):
        with self.lock:
            if self.error is None:self.error=message

    def read(self,allow_fault=False):
        with self.lock:
            error=self.error;sample=copy.deepcopy(self.latest)
        if error and not allow_fault:raise RuntimeError(error)
        if sample is None or not 0 <= (time.monotonic_ns()-sample['timestamp_ns'])/1e9 <= .08:
            raise RuntimeError('No fresh complete six-axis force sample within 80 ms')
        return sample

    def wait_after(self, q_timestamp_ns, timeout=.08, allow_fault=False):
        """Wait for a new compensated sample after an SDK setup pause."""
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            with self.lock:
                error=self.error
                ready=self.latest is not None and self.latest['q_timestamp_ns']>=q_timestamp_ns
            if error and not allow_fault:raise RuntimeError(error)
            if ready:return self.read(allow_fault=allow_fault)
            time.sleep(.002)
        raise RuntimeError('No fresh force paired with post-setup joints within 80 ms')

    def run(self):
        try:
            while not self.stop.is_set():
                try:packet,ancillary,flags,_=self.sock.recvmsg(16,128)
                except socket.timeout:continue
                mono=time.monotonic_ns();wall=time.time_ns();kernel=None;drops=None
                for level,kind,value in ancillary:
                    if level==socket.SOL_SOCKET and kind==35:
                        sec,nsec=struct.unpack('@ll',value[:struct.calcsize('@ll')]);kernel=sec*1_000_000_000+nsec
                    if level==socket.SOL_SOCKET and kind==40:drops=struct.unpack('=I',value[:4])[0]
                if len(packet)!=16 or flags & (socket.MSG_TRUNC|socket.MSG_CTRUNC):
                    self.latch('Truncated CAN packet/ancillary data');continue
                can_id,dlc,data=struct.unpack('=IB3x8s',packet);self.count+=1
                age=None if kernel is None else (wall-kernel)/1e9
                raw={'timestamp_ns':mono,'host_frame_index':self.count,'pose_id':0,'can_id':can_id,
                     'dlc':dlc,'data_hex':data.hex(),'kernel_realtime_ns':kernel,'socket_drop_count':drops,
                     'receive_lag_s':age}
                self.log.write('can',**raw)
                if age is None or not -.005<=age<=.05 or (drops or 0)>0:
                    self.latch('Missing/stale kernel CAN timestamp or socket overflow');continue
                with self.lock:
                    ctx=copy.deepcopy(self.context);armed=self.armed
                for sample in self.decoder.feed(raw):
                    if not sample.get('valid'):
                        self.log.write('invalid_force_pair',**sample)
                        if armed:self.latch('Invalid six-axis frame pair: '+sample.get('reason','unknown'))
                        continue
                    if armed and (sample.get('observed_counter_gap') or 0)>0:
                        self.latch('Observed CAN pair counter discontinuity')
                    if ctx is None:continue
                    q_age=(mono-ctx['q_timestamp_ns'])/1e9
                    if not 0<=q_age<=.12:
                        self.log.write('unpaired_force',**sample,q_age_s=q_age)
                        if armed:self.latch('Robot observation older than 120 ms')
                        continue
                    calculated=self.cal.compensate(sample['wrench_sensor'],ctx['q_rad'],ctx['tcp_link6_m'])
                    record={**ctx,**sample,**calculated,'event':'sample','q_age_s':q_age,
                            'reference_force_N':6.,'feedback_freshness':'unverified_sdk_cache',
                            'calibration_id':self.cal.result['calibration_id'],
                            'validation_status':'experimental_adopted_compensation',
                            'filter':'none','kernel_realtime_ns':kernel,'receive_lag_s':age}
                    self.log.write(**record)
                    force=record['F_press_N'];self.max_force=max(self.max_force,force)
                    with self.lock:self.latest=record
                    if armed:
                        if force>=9 or force < -1:self.latch(f'Force protection: {force:.3f} N')
                        phase=ctx['phase']
                        if phase in ('approach','establish','hold'):
                            if self.contact_ns is None and force>=1.5:
                                self.contact_ns=mono
                                self.log.write('contact',timestamp_ns=mono,force_N=force)
                            if self.contact_ns is not None:
                                self.low_since=(mono if self.low_since is None else self.low_since) if force<1.2 else None
                                if self.low_since is not None and mono-self.low_since>100_000_000:
                                    self.latch('Contact lost: <1.2 N for >0.1 s (sensor samples)')
        except BaseException as exc:
            self.latch('Sensor thread failed: '+repr(exc))

    def close(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=2)
        self.sock.close()
