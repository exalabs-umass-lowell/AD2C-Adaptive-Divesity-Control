#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Sampling (VMAS, IPPO + ESC presets A/B/C). Agents collect samples from a Gaussian-mixture density field; each grid cell can be sampled once.

  python -m adico.run_tasks.experimental.sampling --config A --seed 0
  python -m adico.run_tasks.experimental.sampling --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="sampling")
