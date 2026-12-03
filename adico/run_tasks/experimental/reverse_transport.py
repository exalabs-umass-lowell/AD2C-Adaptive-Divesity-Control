#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Reverse transport (VMAS, IPPO + ESC presets A/B/C). Agents start inside a package and push it to a goal.

  python -m adico.run_tasks.experimental.reverse_transport --config A --seed 0
  python -m adico.run_tasks.experimental.reverse_transport --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="reverse_transport")
