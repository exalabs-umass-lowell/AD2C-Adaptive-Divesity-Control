#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Balance (paper). Use task.n_agents=3 and task.package_mass=2, 3 or 4.

  python -m adico.run_tasks.paper_exp.balance --seed 0 task.n_agents=3 task.package_mass=4
  python -m adico.run_tasks.paper_exp.balance --smoke
"""
from adico.run_tasks.launcher import run_single

# ESC settings used in the paper
ESC = {
    "control_group": "agents",
    "dither_magnitude": 0.1,
    "dither_frequency": 1.0,
    "high_pass_cutoff": 1.0,
    "low_pass_cutoff": 1.0,
    "integrator_gain": -0.01,
    "sampling_period": 1.0,
    "min_snd": 0.0,
    "max_snd": 3.0,
    "use_adaptive_gain": True,
    "gradient_threshold": 5.0,
    "high_gain": -0.02,
    "use_action_loss": False,
    "action_loss_lr": 0.001,
    "reward_scale": 10.0,
}

if __name__ == "__main__":
    run_single(name="balance", config_name="balance_ippo_config", esc_settings=ESC,
               visualize_snd=True, doc=__doc__)
