#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Navigation (paper). 3 agents; number of goals = 3 - agents_with_same_goal + 1.

  python -m adico.run_tasks.paper_exp.navigation --seed 0 task.agents_with_same_goal=1
  python -m adico.run_tasks.paper_exp.navigation --smoke
"""
from adico.run_tasks.launcher import run_single

# ESC settings used in the paper
ESC = {
    "control_group": "agents",
    "dither_magnitude": 0.2,
    "dither_frequency": 1.0,
    "high_pass_cutoff": 1.0,
    "low_pass_cutoff": 1.0,
    "integrator_gain": -0.1,
    "sampling_period": 1.0,
    "min_snd": 0.0,
    "max_snd": 3.0,
    "use_adaptive_gain": True,
    "gradient_threshold": 5.0,
    "high_gain": -0.2,
    "use_action_loss": False,
    "action_loss_lr": 0.001,
    "reward_scale": 1.0,
}

if __name__ == "__main__":
    run_single(name="navigation", config_name="navigation_ippo", esc_settings=ESC, doc=__doc__)
