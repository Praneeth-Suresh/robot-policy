"""Reaction latency for closed-loop evaluation (issue #19). Pure Python, no simulator.

``DelayedObservations`` lags what the policy sees. ``splice_chunk`` implements the
asynchronous rule: a chunk computed while ``elapsed`` control steps passed is already
partly stale, so its first ``elapsed`` actions are dropped.
"""

import collections
import math

__all__ = ["DelayedObservations", "splice_chunk", "inference_delay_steps"]


class DelayedObservations:
    """Return the value pushed ``delay_steps`` pushes ago (the oldest one at the start)."""

    def __init__(self, delay_steps=0):
        if delay_steps < 0:
            raise ValueError("delay_steps must be >= 0")
        self.delay_steps = int(delay_steps)
        self._buffer = collections.deque(maxlen=self.delay_steps + 1)

    def push(self, observation):
        self._buffer.append(observation)
        return self._buffer[0]


def splice_chunk(chunk, elapsed):
    """Drop the part of a new action chunk that already elapsed; keep at least one action."""
    if elapsed < 0:
        raise ValueError("elapsed must be >= 0")
    return chunk[min(int(elapsed), len(chunk) - 1):]


def inference_delay_steps(seconds, control_hz=10):
    """Control steps that pass while a chunk is computed (rounded up)."""
    return math.ceil(seconds * control_hz)
