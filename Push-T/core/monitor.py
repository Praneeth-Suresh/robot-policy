"""Runtime monitor hooks for the inference loop (issue #28).

A monitor sees what failure detectors from the literature need (sample dispersion, as in
STAC, FAIL-Detect and FIPER) without re-implementing the loop. The loop calls
``on_replan(obs_hist, chunks)`` once per replan with several unguided chunks sampled
for the monitor, and ``on_step(info)`` after every env step. Signals are kept in
``trace`` so that a lab can plot them beside the first-violation view and measure
detection lead time with ``lead_time``.
"""

import numpy as np

__all__ = ["Monitor", "DispersionMonitor", "lead_time"]


class Monitor:
    """Base class: override the hooks. ``n_samples`` extra chunks are drawn per replan."""

    n_samples = 1

    def __init__(self):
        self.trace = []
        self.step = 0

    def on_replan(self, obs_hist, chunks):
        """``obs_hist`` (To, 5) and ``chunks`` (n_samples, Tp, 2), both in env units."""

    def on_step(self, info):
        """``info`` is the env's info dict after a control step."""
        self.step += 1

    def record(self, name, value):
        self.trace.append({"step": self.step, "signal": name, "value": float(value)})

    def scalars(self):
        """Per-episode numbers for ``outcome.native`` (gate-scorable)."""
        return {}


class DispersionMonitor(Monitor):
    """Mean per-time-step standard deviation of the sampled chunks, in env units."""

    def __init__(self, n_samples=8, alarm=None):
        super().__init__()
        self.n_samples = n_samples
        self.alarm = alarm
        self.first_alarm_step = None

    def on_replan(self, obs_hist, chunks):
        value = float(np.mean(np.std(np.asarray(chunks), axis=0)))
        self.record("sample_dispersion", value)
        if self.alarm is not None and value > self.alarm and self.first_alarm_step is None:
            self.first_alarm_step = self.step

    def scalars(self):
        values = [t["value"] for t in self.trace if t["signal"] == "sample_dispersion"]
        out = {"monitor_dispersion_max": max(values)} if values else {}
        if self.first_alarm_step is not None:
            out["monitor_first_alarm_step"] = float(self.first_alarm_step)
        return out


def lead_time(alarm_step, failure_step):
    """Steps between the first alarm and the failure; None without an alarm, negative if late."""
    return None if alarm_step is None else failure_step - alarm_step
