#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT

"""
Extremum Seeking Control (ESC), v2.

All new behaviour is opt-in. With the default flags this reproduces the
original controller exactly (used for the CDC Navigation / Balance runs).

New flags:
  align_phase            demodulate with the dither that produced the cost
                         (fixes a one-evaluation phase lag)
  keep_dither_in_bounds  keep setpoint inside [min + a, max - a] so the dither
                         is never clipped (unclipped dither = unbiased gradient)
  normalize_cost         divide the high-passed cost by its running RMS so the
                         integrator gain no longer depends on reward magnitude
  max_step               cap on |setpoint change| per update (SND units)
"""
import numpy as np
from typing import Optional, Tuple


class HighPassFilter:
    def __init__(self, sampling_period: float, cutoff_frequency: float):
        self.dt = sampling_period
        self.wc = cutoff_frequency
        self.alpha = 1.0 / (1.0 + self.wc * self.dt)
        self.prev_input = None
        self.prev_output = 0.0

    def apply(self, x: float) -> float:
        if self.prev_input is None:
            self.prev_input = x
            return 0.0
        y = self.alpha * (self.prev_output + x - self.prev_input)
        self.prev_input = x
        self.prev_output = y
        return y

    def reset(self):
        self.prev_input = None
        self.prev_output = 0.0


class LowPassFilter:
    def __init__(self, sampling_period: float, cutoff_frequency: float):
        self.dt = sampling_period
        self.wc = cutoff_frequency
        self.alpha = (self.dt * self.wc) / (1.0 + self.dt * self.wc)
        self.prev_output = None

    def apply(self, x: float) -> float:
        if self.prev_output is None:
            self.prev_output = x
            return x
        y = self.alpha * x + (1.0 - self.alpha) * self.prev_output
        self.prev_output = y
        return y

    def reset(self):
        self.prev_output = None


class ExtremumSeekingController:
    def __init__(
        self,
        sampling_period: float,
        dither_frequency: float,
        dither_magnitude: float,
        integrator_gain: float,
        initial_value: float,
        high_pass_cutoff: float,
        low_pass_cutoff: float,
        use_adaptive_gain: bool = True,
        grad_threshold: float = 5.0,
        high_gain: float = -0.015,
        min_output: float = 0.0,
        max_output: float = float("inf"),
        # ---- v2 options (defaults = original behaviour) ----
        align_phase: bool = False,
        keep_dither_in_bounds: bool = False,
        normalize_cost: bool = False,
        norm_beta: float = 0.9,
        max_step: Optional[float] = None,
    ):
        self.dt = sampling_period
        self.omega = dither_frequency
        self.a = dither_magnitude
        self.k = integrator_gain
        self.use_adaptive = use_adaptive_gain
        self.gradient_threshold = grad_threshold
        self.high_gain = high_gain
        self.min_output = min_output
        self.max_output = max_output

        self.align_phase = align_phase
        self.keep_dither_in_bounds = keep_dither_in_bounds
        self.normalize_cost = normalize_cost
        self.norm_beta = norm_beta
        self.max_step = max_step

        lo, hi = self._setpoint_bounds()
        if keep_dither_in_bounds and lo > hi:
            raise ValueError("dither_magnitude too large for [min_output, max_output]")
        # A sentinel like -1 ("unconstrained") is not a valid ESC start point.
        self.theta_0 = float(np.clip(initial_value, lo, hi))

        self.hpf = HighPassFilter(sampling_period, high_pass_cutoff)
        self.lpf = LowPassFilter(sampling_period, low_pass_cutoff)

        self.wt = 0.0
        self.integral = 0.0
        self.m2 = 0.0
        self.beta = 0.8
        self.cost_var = None  # running mean square of HPF output
        self.epsilon = 1e-8

    # ------------------------------------------------------------------
    def _setpoint_bounds(self) -> Tuple[float, float]:
        if self.keep_dither_in_bounds:
            return self.min_output + self.a, self.max_output - self.a
        return self.min_output, self.max_output

    def initial_output(self) -> float:
        """Value to apply before the first update (setpoint + dither at phase 0)."""
        return float(
            np.clip(self.theta_0 + self.a * np.sin(self.wt), self.min_output, self.max_output)
        )

    def update(self, cost: float):
        # Phase of the dither that was applied while this cost was produced.
        demod_phase = self.wt

        # 1. Remove DC / slow learning trend
        hpf_output = self.hpf.apply(cost)

        # 2. Optional scale normalisation (makes the gain task independent)
        signal = hpf_output
        if self.normalize_cost:
            if self.cost_var is None:
                if hpf_output != 0.0:
                    self.cost_var = hpf_output ** 2
            else:
                self.cost_var = (
                    self.norm_beta * self.cost_var
                    + (1.0 - self.norm_beta) * hpf_output ** 2
                )
            scale = np.sqrt(self.cost_var) if self.cost_var else 1.0
            signal = hpf_output / (scale + self.epsilon)

        # 3. Demodulate
        demodulated = (2.0 / self.a) * signal * np.sin(demod_phase)

        # 4. Low-pass -> gradient estimate
        lpf_output = self.lpf.apply(demodulated)

        # 5. Gradient RMS (logging + optional adaptive gain)
        self.m2 = self.beta * self.m2 + (1.0 - self.beta) * lpf_output ** 2
        gradient_magnitude = np.sqrt(self.m2)

        if self.use_adaptive and gradient_magnitude > self.gradient_threshold:
            gain = self.high_gain
        else:
            gain = self.k

        # 6. Integrate, with optional step cap
        step = gain * lpf_output * self.dt
        if self.max_step is not None:
            step = float(np.clip(step, -self.max_step, self.max_step))
        self.integral += step

        # 7. Clamp setpoint with anti-windup
        lo, hi = self._setpoint_bounds()
        setpoint_raw = self.theta_0 + self.integral
        setpoint = float(np.clip(setpoint_raw, lo, hi))
        self.integral = setpoint - self.theta_0

        # 8. Perturb. With align_phase the phase advances first, so the
        #    next update demodulates with the dither that is applied now.
        if self.align_phase:
            self.wt = (self.wt + self.omega * self.dt) % (2 * np.pi)
            output = setpoint + self.a * np.sin(self.wt)
        else:
            output = setpoint + self.a * np.sin(self.wt)
            self.wt += self.omega * self.dt
            if self.wt > 2 * np.pi:
                self.wt -= 2 * np.pi

        return output, hpf_output, lpf_output, gradient_magnitude, demodulated, setpoint

    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "theta_0": float(self.theta_0),
            "wt": float(self.wt),
            "integral": float(self.integral),
            "m2": float(self.m2),
            "cost_var": None if self.cost_var is None else float(self.cost_var),
            "hpf_prev_input": None if self.hpf.prev_input is None else float(self.hpf.prev_input),
            "hpf_prev_output": float(self.hpf.prev_output),
            "lpf_prev_output": None if self.lpf.prev_output is None else float(self.lpf.prev_output),
        }

    def load_state_dict(self, state: dict) -> None:
        self.theta_0 = state["theta_0"]
        self.wt = state["wt"]
        self.integral = state["integral"]
        self.m2 = state["m2"]
        self.cost_var = state.get("cost_var")
        self.hpf.prev_input = state["hpf_prev_input"]
        self.hpf.prev_output = state["hpf_prev_output"]
        self.lpf.prev_output = state["lpf_prev_output"]

    def reset(self):
        self.hpf.reset()
        self.lpf.reset()
        self.wt = 0.0
        self.integral = 0.0
        self.m2 = 0.0
        self.cost_var = None

    def get_state(self) -> dict:
        """Get current controller state (kept for older scripts)."""
        return {
            "phase": self.wt,
            "integral": self.integral,
            "m2": self.m2,
            "gradient_magnitude": np.sqrt(self.m2),
        }
