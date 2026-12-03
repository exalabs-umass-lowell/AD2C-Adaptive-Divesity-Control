#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Ball passage (VMAS, IPPO + ESC presets A/B/C). Two agents push a ball through a passage in a wall.

  python -m adico.run_tasks.experimental.ball_passage --config A --seed 0
  python -m adico.run_tasks.experimental.ball_passage --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="ball_passage")
