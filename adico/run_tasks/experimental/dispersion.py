#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Dispersion (VMAS, IPPO + ESC presets A/B/C). All agents start at the same point and must reach goals spread around the arena.

  python -m adico.run_tasks.experimental.dispersion --config A --seed 0
  python -m adico.run_tasks.experimental.dispersion --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="dispersion")
