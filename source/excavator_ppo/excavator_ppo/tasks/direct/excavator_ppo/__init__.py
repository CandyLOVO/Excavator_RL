# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


_TASK_CONFIGS = {
    "chassis_only": "ChassisOnlyEnvCfg",
    "ungated_joint": "UngatedJointEnvCfg",
    "sage": "SageEnvCfg",
}

for task_id, env_cfg_name in _TASK_CONFIGS.items():
    task_kwargs = {
        "env_cfg_entry_point": f"{__name__}.excavator_ppo_env_cfg:{env_cfg_name}",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    }
    if task_id == "ungated_joint":
        # Opt-in profile: keep the paper's matched default PPO configuration
        # intact while allowing the failed always-on baseline to be tuned.
        task_kwargs["rsl_rl_tuned_cfg_entry_point"] = (
            f"{agents.__name__}.rsl_rl_ppo_cfg:UngatedJointPPORunnerCfg"
        )
    gym.register(
        id=task_id,
        entry_point=f"{__name__}.excavator_ppo_env:ExcavatorPpoEnv",
        disable_env_checker=True,
        kwargs=task_kwargs,
    )
