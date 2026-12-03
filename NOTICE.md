# Notices

## ADiCo code (MIT)

Files whose header reads `SPDX-License-Identifier: MIT` are
Copyright (c) 2026 Svar Rajankumar Patel and are licensed under the MIT License
in [`LICENSE`](LICENSE). This includes the Extremum Seeking Control (ESC)
controller and callback, and the task runners.

## Code from DiCo (ProrokLab)

ADiCo builds on the code released with:

> M. Bettini, R. Kortvelesy, A. Prorok. *Controlling Behavioral Diversity in
> Multi-Agent Reinforcement Learning.* ICML 2024.
> https://github.com/proroklab/ControllingBehavioralDiversity

ADiCo's Python package `adico` was called `het_control` in DiCo; the
"upstream" paths below use DiCo's layout. The upstream DiCo repository does not
include a license file, and its source
files carry the notice `Copyright (c) 2024. ProrokLab. All rights reserved.`
The files below keep that notice. **They are not covered by the MIT License in
this repository**; all rights in them remain with ProrokLab.

Unchanged from DiCo:

- `adico/__init__.py`
- `adico/callbacks/snd.py` (upstream `het_control/snd.py`)
- `adico/callbacks/utils.py` (upstream `het_control/utils.py`)
- `adico/environments/__init__.py`
- `adico/models/__init__.py`

Modified from DiCo (each file says so in its header):

- `adico/callbacks/callback.py` (upstream `het_control/callback.py`)
- `adico/environments/vmas.py`
- `adico/models/het_control_mlp_empirical.py`
- `adico/models/utils.py`
- `adico/run.py` (`setup` and `get_experiment` follow upstream; `run_experiment` and ESC wiring are new)

Configuration files that originate from DiCo, unchanged or lightly edited:

- `adico/conf/config.yaml`
- `adico/conf/algorithm/{iddpg,ippo,maddpg,mappo}.yaml`
- `adico/conf/experiment/het_control_experiment.yaml`
- `adico/conf/model/hetcontrolmlpempirical.yaml`
- `adico/conf/task/vmas/{dispersion,navigation,reverse_transport,sampling,simple_tag}.yaml`
- `adico/conf/{dispersion_maddpg,navigation_ippo,navigation_same_goal_ippo,reverse_transport_iddpg,sampling_iddpg,tag_ippo}_config.yaml`

## Dependencies (installed separately, not redistributed here)

| Package | License |
|---|---|
| [BenchMARL](https://github.com/facebookresearch/BenchMARL) | MIT, Meta Platforms, Inc. and affiliates |
| [TorchRL](https://github.com/pytorch/rl) | MIT, Meta Platforms, Inc. and affiliates |
| [TensorDict](https://github.com/pytorch/tensordict) | MIT, Meta Platforms, Inc. and affiliates |
| [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) | GPL-3.0, ProrokLab |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause |
| [Hydra](https://github.com/facebookresearch/hydra) | MIT |

ADiCo is tested with forks of BenchMARL, TorchRL, TensorDict and VMAS under
`github.com/Svar7769/`; each fork keeps its upstream license.
