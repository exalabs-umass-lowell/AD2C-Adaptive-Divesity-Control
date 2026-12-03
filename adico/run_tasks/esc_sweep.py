#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
ESC presets for any VMAS task, with every parameter derived from three choices:

  P  dither period in ESC updates (integer >= 6)
  a  dither amplitude in SND units
  [snd_min, snd_max] the SND range

Time is counted in ESC updates (one update per evaluation, dt = 1), so all
frequencies are in rad/update.

Design rules
  1. omega        = 2*pi / P          integer P: sum(sin) = 0, mean(sin^2) = 1/2 per period
                                      P >= 6: 2*omega <= 2*pi/3 < pi (no aliasing)
  2. omega_h      = omega / 3         HPF passes 83% at omega with 14 deg lead (cos = 0.97)
  3. omega_l      = omega / 3         LPF cuts the 2*omega ripple to 17%, tau ~ 4 updates
  4. norm_beta    = 1 - 1/(2P)        RMS normaliser averages over two dither periods
  5. |k|          = a^2 / (sqrt(2) P) normalised gradient <= sqrt(2)/a, so the setpoint
                                      moves at most one amplitude per dither period
  6. max_step     = a / P             same bound per update, clips noise spikes
  7. feasibility  a >= 2 R P / N      range R crossed in R P / a <= N / 2 updates
  8. bounds       a < R / 2           setpoint lives in [snd_min + a, snd_max - a]
  9. start        theta_0 = centre    minimises worst-case distance to the optimum
 10. objective    discounted, gamma = 1 - 1/max_steps (horizon = episode length)

Usage:
  python -m adico.run_tasks.experimental.<task> --config A --seed 0
  python -m adico.run_tasks.esc_sweep --task <task> --config all --seed 0
"""
import math

import yaml

from adico.run_tasks import launcher

# Hydra config used for each task (all IPPO)
TASK_CONFIGS = {
    "balance": "balance_ippo_config",
    "ball_passage": "ball_passage_ippo_config",
    "ball_trajectory": "ball_trajectory_ippo_config",
    "buzz_wire": "buzz_wire_ippo_config",
    "discovery": "discovery_ippo_config",
    "dispersion": "dispersion_ippo_config",
    "football": "football_ippo_config",
    "navigation": "navigation_ippo",
    "reverse_transport": "reverse_transport_ippo_config",
    "sampling": "sampling_ippo_config",
}

# Presets: (dither period P, dither amplitude a)
PRESETS = {
    "A": (6, 0.20),   # baseline
    "B": (6, 0.30),   # larger dither: faster, more SND oscillation
    "C": (8, 0.25),   # slower dither: more averaging, slower
}


def task_max_steps(task: str, default: int = 100) -> int:
    """Episode length from conf/task/vmas/<task>.yaml (used for gamma)."""
    path = launcher.CONFIG_DIR / "task" / "vmas" / f"{task}.yaml"
    try:
        with open(path) as f:
            return int((yaml.safe_load(f) or {}).get("max_steps", default))
    except FileNotFoundError:
        return default


def design_esc(P: int, a: float, snd_min: float, snd_max: float,
               n_updates: int, max_steps: int, check_feasible: bool = True) -> dict:
    """Derive all ESC parameters from (P, a, range, N). Raises if infeasible."""
    R = snd_max - snd_min
    if not isinstance(P, int) or P < 6:
        raise ValueError(f"P must be an integer >= 6, got {P}")
    if not 0 < a < R / 2:
        raise ValueError(f"need 0 < a < R/2 = {R / 2:.3f}, got a={a}")
    a_min = 2 * R * P / n_updates
    if check_feasible and a < a_min:
        raise ValueError(
            f"infeasible: a={a} < 2RP/N = {a_min:.3f} "
            f"(range cannot be crossed in N/2 = {n_updates // 2} updates); "
            f"increase a or max_frames, or decrease P"
        )
    omega = 2 * math.pi / P
    return {
        "control_group": "agents",
        "initial_snd": snd_min + R / 2,
        "sampling_period": 1.0,
        "dither_frequency": omega,
        "dither_magnitude": a,
        "high_pass_cutoff": omega / 3,
        "low_pass_cutoff": omega / 3,
        "integrator_gain": -(a ** 2) / (math.sqrt(2) * P),
        "max_step": a / P,
        "norm_beta": 1 - 1 / (2 * P),
        "min_snd": snd_min,
        "max_snd": snd_max,
        "use_adaptive_gain": False,
        "align_phase": True,
        "keep_dither_in_bounds": True,
        "normalize_cost": True,
        "objective": "discounted_return",
        "objective_gamma": 1 - 1 / max_steps,
        "reward_scale": 1.0,
        # passed by run.py as Hydra overrides; matches the task YAMLs
        "use_action_loss": True,
        "action_loss_lr": 0.00003,
    }


def main(task: str = None, argv=None) -> None:
    parser = launcher.base_parser(__doc__)
    if task is None:
        parser.add_argument("--task", required=True, choices=sorted(TASK_CONFIGS))
    parser.add_argument("--config", default="all", choices=["all", *PRESETS])
    parser.add_argument("--max-frames", type=int, default=launcher.DEFAULT_FRAMES)
    parser.add_argument("--eval-interval", type=int, default=60_000,
                        help="frames between evaluations = frames per ESC update")
    parser.add_argument("--snd-min", type=float, default=0.0)
    parser.add_argument("--snd-max", type=float, default=3.0)
    args, ov = launcher.parse_cli(parser, argv)
    task = task or args.task
    seed = 0 if args.seed is None else args.seed
    exp = ov["experiment"]

    save_root = launcher.CHECKPOINT_DIR / "esc_sweep"
    if args.smoke:
        args.max_frames = launcher.apply_smoke(exp)
        args.eval_interval = launcher.SMOKE_EVAL_INTERVAL
        save_root = launcher.CHECKPOINT_DIR / "smoke"
        if args.config == "all":
            args.config = "A"
    if args.max_frames % args.eval_interval:
        parser.error("--max-frames must be a multiple of --eval-interval")
    exp.setdefault("evaluation_interval", args.eval_interval)
    launcher.apply_device(exp, args.device, args.dry_run)

    n_updates = args.max_frames // args.eval_interval
    max_steps = task_max_steps(task)
    names = list(PRESETS) if args.config == "all" else [args.config]
    for name in names:
        P, a = PRESETS[name]
        esc = design_esc(P, a, args.snd_min, args.snd_max, n_updates, max_steps,
                         check_feasible=not args.smoke)
        esc.update(ov["esc"])
        R = args.snd_max - args.snd_min
        limit = "smoke test, not checked" if args.smoke else f"limit {n_updates // 2}"
        launcher.launch(
            title=f"{task} | ESC preset {name} (P={P}, a={a}, range crossing {R * P / a:.0f} "
                  f"updates, {limit}) | seed {seed} | {n_updates} ESC updates",
            config_name=TASK_CONFIGS[task],
            save_path=save_root / task / f"cfg_{name}_seed{seed}",
            esc=esc,
            max_frames=args.max_frames,
            desired_snd=esc["initial_snd"],
            overrides=ov,
            seed=seed,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
