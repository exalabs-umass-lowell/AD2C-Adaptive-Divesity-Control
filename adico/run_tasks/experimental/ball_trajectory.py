#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Ball trajectory (VMAS, IPPO + ESC presets A/B/C). Two agents drive a ball along a circular trajectory.

  python -m adico.run_tasks.experimental.ball_trajectory --config A --seed 0
  python -m adico.run_tasks.experimental.ball_trajectory --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="ball_trajectory")
