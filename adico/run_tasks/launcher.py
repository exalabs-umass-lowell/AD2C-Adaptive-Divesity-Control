#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Shared machinery for every runner in paper_exp/ and experimental/.

A runner only declares *what* to run (Hydra config, ESC settings); this module
handles the command line, device choice, smoke-test sizing, the temporary ESC
YAML and the call into adico.run.run_experiment.

Command line understood by all runners:
  --seed N            random seed (the old form seed=N also works)
  --device D          auto (default), cpu, cuda:0, cuda:1, ...
  --smoke             tiny run (3 evaluations, no loggers) to check the install
  --dry-run           print what would run and exit
  group.key=value     Hydra override, group is model, task, experiment or esc
"""
import argparse
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

REPO_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_DIR / "adico" / "conf"
CHECKPOINT_DIR = REPO_DIR / "model_checkpoint"
BASE_ESC_YAML = CONFIG_DIR / "callback" / "escontroller.yaml"

DEFAULT_FRAMES = 12_000_000
SMOKE_EVAL_INTERVAL = 6_000
SMOKE_EXPERIMENT = {
    "on_policy_collected_frames_per_batch": 6_000,
    "on_policy_n_envs_per_worker": 60,
    "on_policy_n_minibatch_iters": 2,
    "on_policy_minibatch_size": 1_000,
    "evaluation_interval": SMOKE_EVAL_INTERVAL,
    "evaluation_episodes": 10,
    "loggers": "[]",
    "create_json": True,
    "render": False,
}
GROUPS = ("model", "task", "experiment", "esc")


# ----------------------------------------------------------------------------- CLI
def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto",
                        help="auto (YAML device if CUDA is available, else cpu), cpu, or e.g. cuda:1")
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the install")
    parser.add_argument("--dry-run", action="store_true", help="print what would run and exit")
    return parser


def parse_value(v: str) -> Any:
    """Cast plain numbers and booleans; keep everything else (lists, null, paths) as text."""
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def parse_cli(parser: argparse.ArgumentParser, argv=None):
    """Return (args, overrides) where overrides = {group: {key: value}}."""
    args, extra = parser.parse_known_args(argv)
    overrides: Dict[str, Dict[str, Any]] = {g: {} for g in GROUPS}
    for item in extra:
        if "=" not in item:
            parser.error(f"unrecognised argument '{item}' (expected --flag or group.key=value)")
        key, value = item.split("=", 1)
        if key == "seed":  # old style
            args.seed = int(value)
            continue
        group, _, name = key.partition(".")
        if group not in GROUPS or not name:
            parser.error(f"override '{item}' must start with one of: {', '.join(g + '.' for g in GROUPS)}")
        overrides[group][name] = parse_value(value)
    return args, overrides


def apply_device(experiment: Dict[str, Any], device: str, dry_run: bool = False) -> None:
    if device != "auto":
        experiment.setdefault("sampling_device", device)
        experiment.setdefault("train_device", device)
        return
    if dry_run:
        return
    import torch
    if not torch.cuda.is_available():
        print("CUDA not available: running on cpu (use --device to override)")
        experiment.setdefault("sampling_device", "cpu")
        experiment.setdefault("train_device", "cpu")


def apply_smoke(experiment: Dict[str, Any]) -> int:
    """Shrink the run for --smoke. Returns the number of frames to train."""
    for k, v in SMOKE_EXPERIMENT.items():
        experiment.setdefault(k, v)
    frames = 3 * SMOKE_EVAL_INTERVAL
    experiment["max_n_frames"] = frames
    experiment["checkpoint_interval"] = frames
    return frames


# ----------------------------------------------------------------------------- ESC config
def esc_from_base(settings: Dict[str, Any], initial_snd: float,
                  cli: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Paper style: escontroller.yaml, then initial SND, then runner settings, then esc.* overrides."""
    with open(BASE_ESC_YAML) as f:
        esc = (yaml.safe_load(f) or {}).get("esc_controller", {})
    esc["initial_snd"] = initial_snd
    esc.update(settings)
    esc.update(cli or {})
    return esc


def print_plan(title: str, config_name: str, esc: Optional[Dict[str, Any]], run_kwargs: Dict[str, Any]) -> None:
    print("=" * 80)
    print(f"{title}   (config: {config_name})")
    print("=" * 80)
    for key in ("seed", "max_frames", "save_path"):
        print(f"  {key:22s} {run_kwargs.get(key)}")
    for group in ("model_overrides", "task_overrides", "experiment_overrides"):
        if run_kwargs.get(group):
            print(f"  {group:22s} {run_kwargs[group]}")
    if esc is None:
        print("  ESC                    off")
    else:
        print("  ESC settings:")
        for k, v in esc.items():
            print(f"    {k:22s} {v:.6g}" if isinstance(v, float) else f"    {k:22s} {v}")
    print()


# ----------------------------------------------------------------------------- run
def launch(*, title: str, config_name: str, save_path: Path, esc: Optional[Dict[str, Any]],
           max_frames: int, desired_snd: float, overrides: Dict[str, Dict[str, Any]],
           seed: Optional[int], dry_run: bool = False, visualize_snd: bool = False) -> None:
    """Write the ESC YAML (if any) and call adico.run.run_experiment."""
    experiment = overrides["experiment"]
    run_kwargs = dict(
        config_path=str(CONFIG_DIR),
        config_name=config_name,
        save_path=str(save_path),
        max_frames=max_frames,
        checkpoint_interval=experiment.get("checkpoint_interval", max_frames),
        desired_snd=desired_snd,
        task_overrides=overrides["task"],
        model_overrides=overrides["model"],
        experiment_overrides=experiment,
        seed=seed,
        use_esc=esc is not None,
        visualize_snd=visualize_snd,
    )
    print_plan(title, config_name, esc, run_kwargs)
    if dry_run:
        return

    from adico.run import run_experiment  # heavy import only when training

    Path(save_path).mkdir(parents=True, exist_ok=True)
    esc_path = None
    try:
        if esc is not None:
            fd, esc_path = tempfile.mkstemp(prefix=f"esc_{config_name}_", suffix=".yaml")
            with os.fdopen(fd, "w") as f:
                yaml.safe_dump({"esc_controller": esc}, f)
        run_experiment(esc_config_path=esc_path, **run_kwargs)
    finally:
        if esc_path:
            os.remove(esc_path)


# ----------------------------------------------------------------------------- fixed-ESC runners
def run_single(*, name: str, config_name: str, esc_settings: Dict[str, Any], esc_on: bool = True,
               visualize_snd: bool = False, doc: str = "", argv=None) -> None:
    """One task with fixed ESC settings (paper runners, tag).

    esc_on=True adds --no-esc (plain DiCo); esc_on=False adds --esc.
    The initial SND target is model.desired_snd (default 0.0).
    """
    parser = base_parser(doc)
    if esc_on:
        parser.add_argument("--no-esc", action="store_true", help="plain DiCo at model.desired_snd")
    else:
        parser.add_argument("--esc", action="store_true", help="enable ESC with this runner's settings")
    args, ov = parse_cli(parser, argv)
    use_esc = (not args.no_esc) if esc_on else args.esc
    exp = ov["experiment"]

    save_path = CHECKPOINT_DIR / f"{name}_ippo"
    if args.smoke:
        apply_smoke(exp)
        save_path = CHECKPOINT_DIR / "smoke" / name
    apply_device(exp, args.device, args.dry_run)

    desired_snd = ov["model"].get("desired_snd", 0.0)
    launch(
        title=f"{name}",
        config_name=config_name,
        save_path=save_path,
        esc=esc_from_base(esc_settings, desired_snd, ov["esc"]) if use_esc else None,
        max_frames=exp.get("max_n_frames", DEFAULT_FRAMES),
        desired_snd=desired_snd,
        overrides=ov,
        seed=args.seed,
        dry_run=args.dry_run,
        visualize_snd=visualize_snd,
    )
