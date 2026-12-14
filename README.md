# Template for Isaac Lab Projects

## ICRA paper experiments

The three paper methods share the robot, terrain generator, reset distribution,
261-dimensional observation, PPO architecture/hyperparameters, 130 s episode
length and training budget. Train them through one command shape:

```bash
python scripts/rsl_rl/train.py --method chassis_only --seed 0 --headless
python scripts/rsl_rl/train.py --method ungated_joint --seed 0 --headless
python scripts/rsl_rl/train.py --method sage --seed 0 --headless
```

The primary ablation is the paired comparison between `ungated_joint`
(`reward_gate = 1`) and `sage` (`reward_gate = g_`). See
[`docs/ICRA_ABLATION_PROTOCOL.md`](docs/ICRA_ABLATION_PROTOCOL.md).

### Always-on Joint tuning profile

The evaluated Always-on checkpoint showed unstable exploration: adaptive KL
raised its learning rate to `1e-2`, while the policy noise grew to `4.62` under
`[-1, 1]` action clipping. To retune that method without silently changing the
matched paper ablation, select the opt-in stable profile:

```bash
python scripts/rsl_rl/train.py \
  --method ungated_joint \
  --agent rsl_rl_tuned_cfg_entry_point \
  --seed 42 --run_name seed42_stable_v1 --headless
```

These runs are written to `logs/rsl_rl/icra_ungated_joint_tuned/`. The profile
uses a fixed `2e-4` learning rate, initial noise `0.7`, entropy coefficient
`0.001`, normalized observations/advantages, and a 96-step rollout. During
training, monitor `Metrics/bucket_contact_rate_50n`,
`Metrics/bucket_contact_force_mean_n`, and `Metrics/upper_action_rms`. The
first metric must become nonzero before completion-rate tuning is meaningful.
`evaluate.py` detects this profile from `params/run_manifest.json` and loads
the matching actor-critic configuration automatically. It can also be selected
explicitly with `--agent rsl_rl_tuned_cfg_entry_point`.

Runs are stored below `logs/rsl_rl/icra_<method>/`. Each run contains periodic
checkpoints plus `params/env.yaml`, `params/agent.yaml`,
`params/run_manifest.json`, and (for a dirty worktree) `params/code.patch`.

Evaluate any checkpoint with the same method selector:

```bash
python scripts/rsl_rl/evaluate.py \
  --method sage \
  --checkpoint logs/rsl_rl/icra_sage/<run>/model_1499.pt \
  --train-seed 42 --test-seed 100 \
  --episodes 100 --output results/sage_seed42 --headless
```

Evaluation uses the deterministic policy mean and exactly one first episode per
parallel environment. A fixed test seed controls terrain generation, initial
position/yaw, and speed command across all three methods. The per-episode CSV
records mutually exclusive outcomes, progress through each terrain type,
tilting, contact, and struggle-recovery metrics; a summary JSON is written next
to it. `g_` remains measured for the ungated ablation even though that method
uses `reward_gate = 1`.

## Overview

This project/repository serves as a template for building projects or extensions based on Isaac Lab.
It allows you to develop in an isolated environment, outside of the core Isaac Lab repository.

**Key Features:**

- `Isolation` Work outside the core Isaac Lab repository, ensuring that your development efforts remain self-contained.
- `Flexibility` This template is set up to allow your code to be run as an extension in Omniverse.

**Keywords:** extension, template, isaaclab

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
  We recommend using the conda or uv installation as it simplifies calling Python scripts from the terminal.

- Clone or copy this project/repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory):

- Using a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    # use 'PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python -m pip install -e source/excavator_ppo

- Verify that the extension is correctly installed by:

    - Listing the available tasks:

        Note: It the task name changes, it may be necessary to update the search pattern `"Template-"`
        (in the `scripts/list_envs.py` file) so that it can be listed.

        ```bash
        # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
        python scripts/list_envs.py
        ```

    - Running a task:

        ```bash
        # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
        python scripts/<RL_LIBRARY>/train.py --task=<TASK_NAME>
        ```

    - Running a task with dummy agents:

        These include dummy agents that output zero or random agents. They are useful to ensure that the environments are configured correctly.

        - Zero-action agent

            ```bash
            # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
            python scripts/zero_agent.py --task=<TASK_NAME>
            ```
        - Random-action agent

            ```bash
            # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
            python scripts/random_agent.py --task=<TASK_NAME>
            ```

### Set up IDE (Optional)

To setup the IDE, please follow these instructions:

- Run VSCode Tasks, by pressing `Ctrl+Shift+P`, selecting `Tasks: Run Task` and running the `setup_python_env` in the drop down menu.
  When running this task, you will be prompted to add the absolute path to your Isaac Sim installation.

If everything executes correctly, it should create a file .python.env in the `.vscode` directory.
The file contains the python paths to all the extensions provided by Isaac Sim and Omniverse.
This helps in indexing all the python modules for intelligent suggestions while writing code.

### Setup as Omniverse Extension (Optional)

We provide an example UI extension that will load upon enabling your extension defined in `source/excavator_ppo/excavator_ppo/ui_extension_example.py`.

To enable your extension, follow these steps:

1. **Add the search path of this project/repository** to the extension manager:
    - Navigate to the extension manager using `Window` -> `Extensions`.
    - Click on the **Hamburger Icon**, then go to `Settings`.
    - In the `Extension Search Paths`, enter the absolute path to the `source` directory of this project/repository.
    - If not already present, in the `Extension Search Paths`, enter the path that leads to Isaac Lab's extension directory directory (`IsaacLab/source`)
    - Click on the **Hamburger Icon**, then click `Refresh`.

2. **Search and enable your extension**:
    - Find your extension under the `Third Party` category.
    - Toggle it to enable your extension.

## Code formatting

We have a pre-commit template to automatically format your code.
To install pre-commit:

```bash
pip install pre-commit
```

Then you can run pre-commit with:

```bash
pre-commit run --all-files
```

## Troubleshooting

### Pylance Missing Indexing of Extensions

In some VsCode versions, the indexing of part of the extensions is missing.
In this case, add the path to your extension in `.vscode/settings.json` under the key `"python.analysis.extraPaths"`.

```json
{
    "python.analysis.extraPaths": [
        "<path-to-ext-repo>/source/excavator_ppo"
    ]
}
```

### Pylance Crash

If you encounter a crash in `pylance`, it is probable that too many files are indexed and you run out of memory.
A possible solution is to exclude some of omniverse packages that are not used in your project.
To do so, modify `.vscode/settings.json` and comment out packages under the key `"python.analysis.extraPaths"`
Some examples of packages that can likely be excluded are:

```json
"<path-to-isaac-sim>/extscache/omni.anim.*"         // Animation packages
"<path-to-isaac-sim>/extscache/omni.kit.*"          // Kit UI tools
"<path-to-isaac-sim>/extscache/omni.graph.*"        // Graph UI tools
"<path-to-isaac-sim>/extscache/omni.services.*"     // Services tools
...
```
