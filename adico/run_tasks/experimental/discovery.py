#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Discovery (VMAS, IPPO + ESC presets A/B/C). Agents coordinate to cover targets as quickly as possible while avoiding collisions.

  python -m adico.run_tasks.experimental.discovery --config A --seed 0
  python -m adico.run_tasks.experimental.discovery --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="discovery")
