#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Check that the ADiCo environment is usable.

    python scripts/check_env.py

Prints versions, where each package is imported from (to confirm the forks are
used), the GPUs PyTorch can see, and runs a few VMAS steps. Exit code 0 = OK.
"""
import importlib
import sys
import traceback

ok = True


def check(label, fn):
    global ok
    try:
        msg = fn()
        print(f"  [ OK ] {label}" + (f": {msg}" if msg else ""))
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"  [FAIL] {label}: {exc.__class__.__name__}: {exc}")
        traceback.print_exc(limit=1, file=sys.stdout)


def pkg(name):
    def _f():
        m = importlib.import_module(name)
        return f"{getattr(m, '__version__', '?')}  ({getattr(m, '__file__', '?')})"
    return _f


def cuda():
    import torch
    if not torch.cuda.is_available():
        return "not available, training will use --device cpu"
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return f"CUDA {torch.version.cuda}; " + ", ".join(f"cuda:{i} {n}" for i, n in enumerate(names))


def vmas_steps():
    import torch
    import vmas
    env = vmas.make_env("navigation", num_envs=4, device="cpu", continuous_actions=True, n_agents=3)
    env.reset()
    for _ in range(3):
        env.step([torch.zeros(4, 2) for _ in range(3)])
    return "navigation, 4 envs, 3 steps"


def adico_imports():
    from adico.callbacks.esc_controller import ExtremumSeekingController
    import adico.run  # noqa: F401  (pulls in BenchMARL, Hydra, the model)
    c = ExtremumSeekingController(1.0, 1.0, 0.2, -0.01, 1.5, 0.3, 0.3, min_output=0.0, max_output=3.0,
                                  keep_dither_in_bounds=True, normalize_cost=True, align_phase=True)
    c.update(0.0)
    return "ESC controller and run.py import"


print(f"Python {sys.version.split()[0]}  ({sys.executable})")
for name in ("torch", "tensordict", "torchrl", "vmas", "benchmarl", "hydra"):
    check(name, pkg(name))
check("GPU", cuda)
check("VMAS", vmas_steps)
check("adico", adico_imports)

print("\nAll checks passed." if ok else "\nSome checks failed; see above.")
sys.exit(0 if ok else 1)
