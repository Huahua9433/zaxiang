"""Pure bounded normal admittance for the experimental point-hold demo."""
import math


class NoContactError(RuntimeError):
    """Normal search exhausted without detected contact; eligible for planned return."""


class NormalHold:
    def __init__(self, max_depth, hold_s=30., gain=.0005, max_speed=.001,
                 seek_speed=.0005, period=.04, filter_tau=.10, deadband=.20,
                 establish_timeout=30.):
        if not 0 < max_depth <= .02 or not 30 <= hold_s <= 300:
            raise ValueError("Invalid normal travel/hold duration")
        if not 0 < gain <= .002 or not 0 < max_speed <= .002:
            raise ValueError("Invalid force gain/normal speed")
        if not 0 < period <= .1 or not 0 < filter_tau <= 1 or not 0 <= deadband <= 2 or not 5 <= establish_timeout <= 60:
            raise ValueError("Invalid controller cadence/filter/deadband")
        self.max_depth, self.hold_s = max_depth, hold_s
        self.gain, self.max_speed, self.seek_speed, self.period = gain, max_speed, seek_speed, period
        self.filter_tau, self.deadband = filter_tau, deadband
        self.establish_timeout = establish_timeout
        self.depth = 0.
        self.contact_time = self.hold_time = self.band_start = self.low_start = None
        self.last_time = self.start_time = None
        self.filtered = None
        self.phase = "approach"

    def update(self, now, force):
        if not math.isfinite(now) or not math.isfinite(force):
            raise RuntimeError("Nonfinite force/time")
        dt = self.period if self.last_time is None else now-self.last_time
        if not 0 < dt <= .15:
            raise RuntimeError("Control cycle missed deadline (>150 ms) or clock reversed")
        self.last_time = now
        if self.start_time is None:
            self.start_time = now
        if force >= 9 or force < -1:
            raise RuntimeError("Overforce >=9 N or wrong force direction <-1 N")
        alpha = 1-math.exp(-dt/self.filter_tau)
        self.filtered = force if self.filtered is None else self.filtered+alpha*(force-self.filtered)
        events=[]
        if self.contact_time is None and force >= 1.5:
            self.contact_time=now
            self.phase="establish"
            events.append("contact")
        if self.contact_time is None:
            if now-self.start_time > self.max_depth/self.seek_speed+2 or self.depth >= self.max_depth:
                raise NoContactError("No contact within bounded approach; check plane/tool geometry")
            self.depth=min(self.max_depth,self.depth+self.seek_speed*dt)
        else:
            self.low_start = (now if self.low_start is None else self.low_start) if force < 1.2 else None
            if self.low_start is not None and now-self.low_start > .1:
                raise RuntimeError("Contact lost: <1.2 N for >0.1 s")
            self.band_start=(now if self.band_start is None else self.band_start) if 4.8<=force<=7.2 else None
            if self.hold_time is None:
                if self.band_start is not None and now-self.band_start >= .5:
                    self.hold_time=now
                    self.phase="hold"
                    events.append("hold_start")
                elif now-self.contact_time > self.establish_timeout:
                    raise RuntimeError("6 N band not established within bounded contact adjustment")
            error=6-self.filtered
            error=math.copysign(max(0.,abs(error)-self.deadband),error)
            speed=max(-self.max_speed,min(self.max_speed,self.gain*error))
            self.depth=max(0.,min(self.max_depth,self.depth+speed*dt))
            if (self.hold_time is None and self.depth>=self.max_depth and
                    self.filtered<4.8 and now-self.contact_time>1.):
                raise RuntimeError("Maximum normal travel reached before 6 N band")
        # Holding duration never resets or discards bad force intervals.
        complete=self.hold_time is not None and now-self.hold_time >= self.hold_s
        return self.depth,events,complete
