#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT

"""
Callback for integrating Extremum Seeking Control with BenchMARL experiments.

All v2 options default to the original behaviour, so old runners reproduce
the CDC results unchanged.
"""
from typing import List, Optional

import numpy as np
import torch
from tensordict import TensorDictBase
from benchmarl.experiment.callback import Callback

from adico.models.het_control_mlp_empirical import HetControlMlpEmpirical
from adico.callbacks.callback import get_het_model
from adico.callbacks.esc_controller import ExtremumSeekingController


OBJECTIVES = ("sum_return", "mean_return", "discounted_return")


class ESCCallback(Callback):
    """Tunes the DiCo SND target with ESC, one update per evaluation."""

    def __init__(
        self,
        control_group: str,
        initial_snd: float,
        dither_magnitude: float = 0.1,
        dither_frequency: float = 0.5,
        integrator_gain: float = -0.01,
        high_pass_cutoff: float = 0.1,
        low_pass_cutoff: float = 0.05,
        use_adaptive_gain: bool = True,
        grad_threshold: float = 5.0,
        high_gain: float = -0.015,
        sampling_period: float = 1.0,
        min_snd: float = 0.0,
        max_snd: float = 3.0,
        reward_scale: float = 1.0,
        # ---- v2 options (defaults = original behaviour) ----
        objective: str = "sum_return",
        objective_gamma: float = 0.99,
        align_phase: bool = False,
        keep_dither_in_bounds: bool = False,
        normalize_cost: bool = False,
        norm_beta: float = 0.9,
        max_step: Optional[float] = None,
    ):
        super().__init__()
        if objective not in OBJECTIVES:
            raise ValueError(f"Unknown ESC objective '{objective}', expected one of {OBJECTIVES}")

        self.control_group = control_group
        self.initial_snd = initial_snd
        self.min_snd = min_snd
        self.max_snd = max_snd
        self.reward_scale = reward_scale
        self.objective = objective
        self.objective_gamma = objective_gamma

        self.esc_params = {
            "sampling_period": sampling_period,
            "dither_frequency": dither_frequency,
            "dither_magnitude": dither_magnitude,
            "integrator_gain": integrator_gain,
            "initial_snd": initial_snd,
            "high_pass_cutoff": high_pass_cutoff,
            "low_pass_cutoff": low_pass_cutoff,
            "use_adaptive_gain": use_adaptive_gain,
            "gradient_threshold": grad_threshold,
            "high_gain": high_gain,
            "min_snd": min_snd,
            "max_snd": max_snd,
            "reward_scale": reward_scale,
            "objective": objective,
            "objective_gamma": objective_gamma,
            "align_phase": align_phase,
            "keep_dither_in_bounds": keep_dither_in_bounds,
            "normalize_cost": normalize_cost,
            "norm_beta": norm_beta,
            "max_step": max_step,
        }

        self.model: Optional[HetControlMlpEmpirical] = None
        self.controller: Optional[ExtremumSeekingController] = None

    # ------------------------------------------------------------------
    def on_setup(self) -> None:
        hparams = {
            "esc_control_group": self.control_group,
            **{f"esc_{k}": v for k, v in self.esc_params.items()},
        }
        self.experiment.logger.log_hparams(**hparams)

        if self.control_group not in self.experiment.group_policies:
            print(f"\nWARNING: ESC control group '{self.control_group}' not found. Disabling controller.\n")
            return

        policy = self.experiment.group_policies[self.control_group]
        self.model = get_het_model(policy)

        if not isinstance(self.model, HetControlMlpEmpirical):
            print(f"\nWARNING: Compatible model not found for group '{self.control_group}'. Disabling ESC.\n")
            self.model = None
            return

        p = self.esc_params
        self.controller = ExtremumSeekingController(
            sampling_period=p["sampling_period"],
            dither_frequency=p["dither_frequency"],
            dither_magnitude=p["dither_magnitude"],
            integrator_gain=p["integrator_gain"],
            initial_value=self.initial_snd,
            high_pass_cutoff=p["high_pass_cutoff"],
            low_pass_cutoff=p["low_pass_cutoff"],
            use_adaptive_gain=p["use_adaptive_gain"],
            grad_threshold=p["gradient_threshold"],
            high_gain=p["high_gain"],
            min_output=self.min_snd,
            max_output=self.max_snd,  # previously missing: integrator wound up past max_snd
            align_phase=p["align_phase"],
            keep_dither_in_bounds=p["keep_dither_in_bounds"],
            normalize_cost=p["normalize_cost"],
            norm_beta=p["norm_beta"],
            max_step=p["max_step"],
        )
        if self.controller.theta_0 != self.initial_snd:
            print(f"   [ESC] initial_snd={self.initial_snd} is outside the ESC range; "
                  f"starting from {self.controller.theta_0:.3f} instead.")

        self.model.desired_snd[:] = self.controller.initial_output()

        print(f"\n✅ ESC controller initialised for group '{self.control_group}'.")
        for k, v in p.items():
            print(f"   {k}: {v}")
        print()

    # ------------------------------------------------------------------
    def _episode_objective(self, rollout: TensorDictBase) -> Optional[float]:
        reward_key = ("next", self.control_group, "reward")
        if reward_key not in rollout.keys(include_nested=True):
            return None

        # Cut at the first done. BenchMARL's logger already does this, but only
        # when a logger or create_json is active.
        done_key = ("next", "done")
        if done_key in rollout.keys(include_nested=True):
            done = rollout.get(done_key).reshape(rollout.batch_size[0], -1).any(-1)
            idx = done.nonzero()
            if idx.numel() > 0:
                rollout = rollout[: int(idx[0, 0]) + 1]

        r = rollout.get(reward_key)
        r = r.reshape(r.shape[0], -1)  # [T, n_agents]

        if self.objective == "sum_return":  # original: sum over time and agents
            value = r.sum()
        elif self.objective == "mean_return":  # matches eval/agents/reward/episode_reward
            value = r.sum(0).mean()
        else:  # discounted_return: finishing sooner scores higher
            w = self.objective_gamma ** torch.arange(r.shape[0], device=r.device, dtype=r.dtype)
            value = (w[:, None] * r).sum(0).mean()
        return float(value.item())

    def on_evaluation_end(self, rollouts: List[TensorDictBase]) -> None:
        if self.model is None or self.controller is None:
            return

        with torch.no_grad():
            episode_values = [v for v in (self._episode_objective(r) for r in rollouts) if v is not None]

        if not episode_values:
            print("\nWARNING: No episode rewards found. Skipping ESC update.\n")
            return

        mean_reward = float(np.mean(episode_values))
        reward_std = float(np.std(episode_values))
        cost = -mean_reward / self.reward_scale  # ESC minimises cost

        previous_snd = self.model.desired_snd.item()
        previous_setpoint = self.controller.theta_0 + self.controller.integral

        (perturbed_output, hpf_output, gradient_estimate,
         gradient_magnitude, demodulated, setpoint) = self.controller.update(cost)

        perturbed_output_clamped = float(np.clip(perturbed_output, self.min_snd, self.max_snd))
        self.model.desired_snd[:] = perturbed_output_clamped

        update_step = self.model.desired_snd.item() - previous_snd
        setpoint_change = setpoint - previous_setpoint
        using_high_gain = (
            self.controller.use_adaptive
            and gradient_magnitude > self.controller.gradient_threshold
        )

        print(
            f"[ESC] Step {self.experiment.n_iters_performed:6d} | "
            f"Obj: {mean_reward:+9.4f} ±{reward_std:7.4f} | "
            f"SND: {previous_snd:.4f} → {self.model.desired_snd.item():.4f} (Δ={update_step:+.4f}) | "
            f"Setpoint: {previous_setpoint:.4f} → {setpoint:.4f} (Δ={setpoint_change:+.4f}) | "
            f"Grad: {gradient_estimate:+.5f} (RMS: {gradient_magnitude:.5f})"
            + (" [HIGH GAIN]" if using_high_gain else "")
        )

        cost_var = self.controller.cost_var
        logs = {
            "esc/reward_mean": mean_reward,
            "esc/reward_std": reward_std,
            "esc/cost": cost,
            "esc/lpf_input": demodulated,
            "esc/snd_actual": self.model.desired_snd.item(),
            "esc/snd_actual_previous": previous_snd,
            "esc/snd_update_step": update_step,
            "esc/snd_setpoint": setpoint,
            "esc/snd_setpoint_previous": previous_setpoint,
            "esc/snd_setpoint_change": setpoint_change,
            "esc/perturbation_current": perturbed_output_clamped - setpoint,
            "esc/perturbation_raw": perturbed_output - setpoint,
            "esc/gradient_estimate": gradient_estimate,
            "esc/gradient_magnitude": gradient_magnitude,
            "esc/hpf_output": hpf_output,
            "esc/cost_rms": float(np.sqrt(cost_var)) if cost_var else 0.0,
            "esc/integrator_state": self.controller.integral,
            "esc/phase": self.controller.wt,
            "esc/m2": self.controller.m2,
            "esc/using_high_gain": float(using_high_gain),
        }
        self.experiment.logger.log(logs, step=self.experiment.n_iters_performed)

    # ------------------------------------------------------------------
    def on_state_dict(self, state_dict):
        if self.controller is None or self.model is None:
            return
        state_dict[f"esc_{self.control_group}"] = {
            "controller": self.controller.state_dict(),
            "desired_snd": float(self.model.desired_snd.item()),
        }

    def on_load_state_dict(self, state_dict):
        saved = state_dict.get(f"esc_{self.control_group}")
        if saved is None:
            print("[ESC] Checkpoint has no ESC state; controller starts fresh.")
            return
        if self.controller is None or self.model is None:
            raise RuntimeError("Cannot restore ESC: controller is not initialized.")

        self.controller.load_state_dict(saved["controller"])
        with torch.no_grad():
            self.model.desired_snd.fill_(saved["desired_snd"])
        print(
            f"[ESC] Restored phase={self.controller.wt:.4f}, "
            f"integral={self.controller.integral:.6f}, "
            f"SND={self.model.desired_snd.item():.4f}"
        )
