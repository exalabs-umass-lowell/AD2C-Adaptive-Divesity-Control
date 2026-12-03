#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
"""
Buzz wire (VMAS, IPPO + ESC presets A/B/C). Two agents linked to a mass play the buzz wire game in a straight corridor; touching a border ends the episode.

  python -m adico.run_tasks.experimental.buzz_wire --config A --seed 0
  python -m adico.run_tasks.experimental.buzz_wire --smoke
"""
from adico.run_tasks.esc_sweep import main

if __name__ == "__main__":
    main(task="buzz_wire")
