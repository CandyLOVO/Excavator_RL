# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 48       # 每环境48步，收集更多时序信息（1024×48=49152 样本/iter）
    max_iterations = 1500        # 充分训练：1500 iter × 49152 ≈ 7370万样本
    save_interval = 100          # 每100轮保存，便于挑选最优模型
    experiment_name = "excavator_ppo"
    clip_actions = 1.0           # 将动作裁剪到 [-1, 1]，确保 action_scale 等缩放系数语义正确
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128, 64],   # 三层网络：更强的表达能力处理253维观测
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.008,      # 适度探索，避免过早收敛
        num_learning_epochs=8,   # 更多梯度更新轮次，充分利用每批样本
        num_mini_batches=4,      # batch_size=12288，梯度估计更稳定
        learning_rate=3.0e-4,    # 标准PPO学习率，配合adaptive schedule自动调整
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class UngatedJointPPORunnerCfg(PPORunnerCfg):
    """Stable PPO settings for the harder always-on six-action baseline.

    The original adaptive-KL run raised the effective learning rate from
    3e-4 to 1e-2 and its action standard deviation grew from 1.0 to 4.62.
    Since actions are clipped to [-1, 1], that regime destroys useful
    fine-grained arm exploration.  A longer rollout also lets GAE observe a
    complete deploy-contact-load sequence instead of only its early cost.
    """

    num_steps_per_env = 96
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.7,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=2.0e-4,
        schedule="fixed",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=0.5,
        normalize_advantage_per_mini_batch=True,
    )
