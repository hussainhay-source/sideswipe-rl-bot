"""Live conditions for training and evaluation (wraps one ScreenEnv episode).

Measured on the deployed model (evaluation/live_conditions_probe.py,
docs/handoff/GSB-LIVE-STUTTER-AND-LATENCY.md): a 2-step observation delay
(~66 ms, the live frame age) halves ball chasing, and the live runtime holds
each decision for 3 frames (launcher LIVE_DECISION_HZ = 10).  This wrapper
gives the policy the same conditions in the simulator:

* ``action_repeat`` k: one policy decision drives k simulator steps (the
  rewards are summed; the episode stops early when it ends);
* observation delay: per episode d ~ U{0..obs_delay_max_steps} simulator
  steps - the policy sees the observation from d steps ago;
* lost frames: per episode p ~ U[0, obs_drop_max] - with probability p the
  previous observation is shown again.
* control stops (GSB-TRAINING-V3.md): per episode a share f ~ U[0,
  stop_frac_max] of the simulator steps falls in stops of 5-45 steps
  (0.17-1.5 s) in which the car gets the neutral action (nothing pressed) -
  the live safety gate releases every key while the calibration is missing.
* action latency (GSB-TRAINING-RESEARCH.md R2): per episode d ~
  U{0..act_delay_max_steps}; the keys reach the car d simulator steps after
  the decision (the probes' key-to-motion latency varies by ~0.1 s);
* decision jitter (R2): with probability ``decision_jitter`` a decision
  lasts one simulator step more or less than ``action_repeat`` (half each;
  the live decision interval is not exactly 3 frames).
All are drawn from the episode's reset seed, so an episode replays
bit-identically (exact resume).  The simulator itself is unchanged.  The two
R2 switches draw from the stream only when on, so the default stream is the
one of before.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np


class LiveConditionsEnv:
    def __init__(self, env: Any, *, action_repeat: int = 1, obs_delay_max_steps: int = 0,
                 obs_drop_max: float = 0.0, stop_frac_max: float = 0.0,
                 act_delay_max_steps: int = 0, decision_jitter: float = 0.0,
                 obs_delay_min_steps: int = 0, act_delay_min_steps: int = 0) -> None:
        # 2026-12-15: minimum delays (the live chain measured ~133 ms state-to-key,
        # GSB-V9-LOG.md); 0 = before (the same random stream)
        if not 0 <= int(obs_delay_min_steps) <= int(obs_delay_max_steps) or \
                not 0 <= int(act_delay_min_steps) <= max(int(act_delay_max_steps), 0):
            raise ValueError("delay minimum out of range")
        self.obs_delay_min_steps = int(obs_delay_min_steps)
        self.act_delay_min_steps = int(act_delay_min_steps)
        if int(action_repeat) < 1 or int(obs_delay_max_steps) < 0 or not 0.0 <= float(obs_drop_max) < 1.0:
            raise ValueError("live conditions out of range")
        if not 0.0 <= float(stop_frac_max) < 0.9:
            raise ValueError("stop_frac_max out of range")
        if not 0 <= int(act_delay_max_steps) <= 6 or not 0.0 <= float(decision_jitter) <= 1.0:
            raise ValueError("act_delay_max_steps / decision_jitter out of range")
        self.act_delay_max_steps = int(act_delay_max_steps)
        self.decision_jitter = float(decision_jitter)
        self.act_delay_steps = 0
        self._act_queue: deque = deque()
        self.last_repeat = int(action_repeat)
        self.stop_frac_max = float(stop_frac_max)
        self.stop_frac = 0.0
        self._stop_left = 0
        self.stopped_steps = 0
        self.env = env
        self.action_repeat = int(action_repeat)
        self.obs_delay_max_steps = int(obs_delay_max_steps)
        self.obs_drop_max = float(obs_drop_max)
        self._rng = np.random.default_rng(0)
        self._buffer: deque = deque(maxlen=1)
        self._shown: Optional[np.ndarray] = None
        self.delay_steps = 0
        self.drop_p = 0.0
        self.listener = SimpleNamespace(new_contacts=[])

    def __getattr__(self, name: str) -> Any:  # everything else is the wrapped env
        return getattr(self.env, name)

    def _observe(self, obs: Any) -> np.ndarray:
        self._buffer.append(np.asarray(obs))
        out = self._buffer[0]
        if self._shown is not None and self.drop_p > 0 and self._rng.random() < self.drop_p:
            out = self._shown
        self._shown = out
        return out

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._rng = np.random.default_rng([0 if seed is None else int(seed), 7919])
        self.delay_steps = int(self._rng.integers(self.obs_delay_min_steps, self.obs_delay_max_steps + 1))
        self.drop_p = float(self._rng.uniform(0.0, self.obs_drop_max)) if self.obs_drop_max > 0 else 0.0
        self._buffer = deque(maxlen=self.delay_steps + 1)
        self._shown = None
        self.listener = SimpleNamespace(new_contacts=[])
        self.stop_frac = float(self._rng.uniform(0.0, self.stop_frac_max)) if self.stop_frac_max > 0 else 0.0
        self._stop_left = 0
        self.stopped_steps = 0
        self.act_delay_steps = (int(self._rng.integers(self.act_delay_min_steps, self.act_delay_max_steps + 1))
                                if self.act_delay_max_steps > 0 else 0)
        neutral = np.asarray(self.NEUTRAL_ACTION, dtype=np.int64)
        self._act_queue = deque([neutral] * self.act_delay_steps)
        return self._observe(obs), info

    NEUTRAL_ACTION = (1, 0, 0, 0)
    STOP_MIN_STEPS, STOP_MAX_STEPS = 5, 45

    def _stopped(self) -> bool:
        if self.stop_frac <= 0.0:
            return False
        if self._stop_left <= 0:
            mean_len = 0.5 * (self.STOP_MIN_STEPS + self.STOP_MAX_STEPS)
            start_p = self.stop_frac / ((1.0 - self.stop_frac) * mean_len)
            if self._rng.random() < start_p:
                self._stop_left = int(self._rng.integers(self.STOP_MIN_STEPS, self.STOP_MAX_STEPS + 1))
        if self._stop_left > 0:
            self._stop_left -= 1
            self.stopped_steps += 1
            return True
        return False

    def step(self, action: Any):
        total = 0.0
        contacts: list = []
        obs = None
        term = trunc = False
        info: dict = {}
        repeat = self.action_repeat
        if self.decision_jitter > 0.0 and self._rng.random() < self.decision_jitter:
            repeat = max(1, repeat + (1 if self._rng.random() < 0.5 else -1))
        self.last_repeat = repeat
        for _ in range(repeat):
            sent = np.asarray(self.NEUTRAL_ACTION, dtype=np.int64) if self._stopped() else action
            if self.act_delay_steps > 0:
                self._act_queue.append(np.asarray(sent, dtype=np.int64))
                sent = self._act_queue.popleft()
            obs, r, term, trunc, info = self.env.step(sent)
            total += float(r)
            contacts.extend(getattr(self.env.listener, "new_contacts", []) or [])
            self._buffer.append(np.asarray(obs))   # every simulator step ages the delay buffer
            if term or trunc:
                break
        self._buffer.pop()                          # the last one is re-added by _observe
        self.listener = SimpleNamespace(new_contacts=contacts)
        return self._observe(obs), total, term, trunc, info


def wrap(env: Any, *, action_repeat: int = 1, obs_delay_max_steps: int = 0, obs_drop_max: float = 0.0,
         stop_frac_max: float = 0.0, act_delay_max_steps: int = 0, decision_jitter: float = 0.0,
         obs_delay_min_steps: int = 0, act_delay_min_steps: int = 0) -> Any:
    """The env unchanged when every condition is off (backward compatible)."""
    if (action_repeat == 1 and obs_delay_max_steps == 0 and obs_drop_max == 0.0 and stop_frac_max == 0.0
            and act_delay_max_steps == 0 and decision_jitter == 0.0):
        return env
    return LiveConditionsEnv(env, action_repeat=action_repeat, obs_delay_max_steps=obs_delay_max_steps,
                             obs_drop_max=obs_drop_max, stop_frac_max=stop_frac_max,
                             act_delay_max_steps=act_delay_max_steps, decision_jitter=decision_jitter,
                             obs_delay_min_steps=obs_delay_min_steps, act_delay_min_steps=act_delay_min_steps)
