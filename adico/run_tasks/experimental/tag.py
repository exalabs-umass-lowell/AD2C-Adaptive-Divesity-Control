#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Tag (VMAS simple_tag, IPPO). Adversaries chase good agents. Runs plain DiCo by
default; --esc turns on ESC for the adversary team with the settings below.
Not covered by esc_sweep because it has two competing teams.

  python -m adico.run_tasks.experimental.tag --seed 0
  python -m adico.run_tasks.experimental.tag --esc --seed 0
"""
from adico.run_tasks.launcher import run_single

ESC = {
    "control_group": "adversary",
    "dither_magnitude": 0.2,
    "dither_frequency": 1.0,
    "high_pass_cutoff": 0.5,
    "low_pass_cutoff": 0.5,
    "integrator_gain": -0.1,
    "sampling_period": 1.0,
    "min_snd": 0.0,
    "max_snd": 10.0,
    "use_adaptive_gain": True,
    "gradient_threshold": 5.0,
    "high_gain": -0.2,
    "simple_tag_freeze_policy": False,
    "simple_tag_freeze_policy_after_frames": 1_000_000,
    "use_action_loss": False,
    "action_loss_lr": 0.001,
    "reward_scale": 100.0,
}

if __name__ == "__main__":
    run_single(name="tag", config_name="tag_ippo_config", esc_settings=ESC, esc_on=False, doc=__doc__)
