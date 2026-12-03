#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Football (VMAS, IPPO + ESC presets A/B/C). A team of agents plays football against an opponent team (scripted by default).

  python -m adico.run_tasks.experimental.football --config A --seed 0
  python -m adico.run_tasks.experimental.football --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="football")
