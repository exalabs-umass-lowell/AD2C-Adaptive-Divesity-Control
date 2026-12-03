<div align="center">

# ADiCo: Adaptive Diversity Control

**Optimizing Team Behavior via Extremum-seeking Control in Multi-agent Reinforcement Learning**

[Svar Rajankumar Patel](YOUR_WEBSITE_URL) · Kshitij Jerath<br>
EXA Lab, University of Massachusetts Lowell · IEEE CDC 2026

[![Paper](https://img.shields.io/badge/arXiv-2610.18808-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.18808)
[![Project page](https://img.shields.io/badge/Project-Page-2ea44f?logo=githubpages&logoColor=white)](https://svar7769.github.io/adico/)
[![Website](https://img.shields.io/badge/Author-Website-0a66c2?logo=googlechrome&logoColor=white)](YOUR_WEBSITE_URL)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)

<img src="https://svar7769.github.io/adico/assets/figures/adico-framework.svg" width="85%" alt="ADiCo framework: ESC tunes the DiCo SND target from evaluation reward">

</div>

ADiCo tunes how behaviourally different the agents in a multi-agent team are,
while they learn. It builds on [DiCo](https://github.com/proroklab/ControllingBehavioralDiversity),
which holds a team at a fixed diversity target (System Neural Diversity, SND), and
adds **extremum seeking control (ESC)** to find a good target automatically
instead of grid-searching it.

**How it works.** Training alternates between two timescales. Within each
training epoch, the policies learn at a fixed SND target. After each evaluation,
ESC perturbs the target slightly, estimates how team reward changes with it,
and moves the target towards higher reward.

## Installation

Tested on Ubuntu with an NVIDIA GPU. You need conda, git, g++ and an NVIDIA
driver that supports CUDA 12.8 (version 570 or newer; check with `nvidia-smi`).

```bash
mkdir ADiCo && cd ADiCo
git clone https://github.com/Svar7769/adaptive-diversity-control.git
cd adaptive-diversity-control
bash scripts/setup_linux.sh
conda activate adico
```

The setup script takes about 10 to 15 minutes. It creates a conda env named
`adico`, installs PyTorch 2.10, clones the tested versions of TensorDict,
TorchRL, VMAS and BenchMARL next to this repo, and installs everything. To check
the environment again later, run `python scripts/check_env.py`.

Then run a one-minute training test:

```bash
python -m adico.run_tasks.paper_exp.navigation --smoke
```

If it ends with `Experiment completed successfully`, you are ready.
Run all commands from inside `adaptive-diversity-control/`.

## Running experiments

### Paper experiments

Navigation and Balance with the ESC settings from the paper (12M frames each).

```bash
# Navigation, 3 agents. Number of goals = 3 - agents_with_same_goal + 1
python -m adico.run_tasks.paper_exp.navigation --seed 0 task.agents_with_same_goal=1

# Balance, 3 agents, load mass 2, 3 or 4
python -m adico.run_tasks.paper_exp.balance --seed 0 task.n_agents=3 task.package_mass=4
```

The paper reports five seeds:

```bash
for s in 0 1 2 3 4; do python -m adico.run_tasks.paper_exp.navigation --seed $s; done
```

### Other VMAS tasks

Each task in `adico/run_tasks/experimental/` runs ADiCo with three ESC presets:
A (baseline), B (larger perturbation, faster) and C (slower, smoother).

```bash
python -m adico.run_tasks.experimental.dispersion --config A --seed 0
python -m adico.run_tasks.experimental.ball_passage --config all --seed 0   # A, B and C in turn
```

Available tasks: `ball_passage`, `ball_trajectory`, `buzz_wire`, `discovery`,
`dispersion`, `football`, `reverse_transport`, `sampling` and `tag`. Tag runs
plain DiCo unless you add `--esc`.

### Common options

| Option | Meaning |
|---|---|
| `--seed N` | Random seed |
| `--device cuda:1` | Pick a GPU (default: the config's device, or CPU if no GPU) |
| `--smoke` | Tiny run to check things work |
| `--dry-run` | Print the settings and exit |
| `--no-esc` | Paper runners only: plain DiCo at a fixed target |
| `group.key=value` | Override any setting, e.g. `task.n_agents=4`, `model.desired_snd=0.5`, `experiment.lr=0.0001` |

Runs log to Weights & Biases by default. Without an account, add
`experiment.create_json=true experiment.render=false 'experiment.loggers=[]'`.

### Where results go

| Run | Folder |
|---|---|
| Paper experiments | `model_checkpoint/navigation_ippo/`, `model_checkpoint/balance_ippo/` |
| Other tasks | `model_checkpoint/esc_sweep/<task>/cfg_<preset>_seed<N>/` |
| Smoke tests | `model_checkpoint/smoke/` |

## Repository layout

```
adico/
  callbacks/esc_controller.py   ESC: perturbation, filters, gradient estimate, integrator
  callbacks/esc_callback.py     updates the DiCo SND target after each evaluation
  models/                       DiCo policy model
  run.py                        builds and runs a BenchMARL experiment
  run_tasks/
    paper_exp/                  navigation.py, balance.py
    experimental/               one file per other VMAS task
    esc_sweep.py                ESC presets A/B/C and how their parameters are derived
    launcher.py                 shared command line for all runners
  conf/                         Hydra configs: tasks, algorithms, model, experiment
scripts/                        setup_linux.sh, check_env.py
```

## Citation

```bibtex
@misc{patel2026adico,
  title         = {Optimizing Team Behavior via Extremum-seeking Control in Multi-agent Reinforcement Learning},
  author        = {Patel, Svar Rajankumar and Jerath, Kshitij},
  year          = {2026},
  eprint        = {2610.18808},
  archivePrefix = {arXiv},
  primaryClass  = {cs.MA}
}
```

Please also cite DiCo (Bettini, Kortvelesy and Prorok, ICML 2024).

## License

ADiCo's own code is MIT licensed. Files that come from DiCo keep ProrokLab's
copyright notice and are not covered by the MIT license; see [NOTICE.md](NOTICE.md).
Built on [BenchMARL](https://github.com/facebookresearch/BenchMARL),
[TorchRL](https://github.com/pytorch/rl) and
[VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator).
