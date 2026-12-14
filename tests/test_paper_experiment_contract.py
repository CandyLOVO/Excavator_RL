"""Static regression tests for the ICRA experiment contract.

These tests intentionally avoid importing Isaac Sim so they can run in a
lightweight CI environment.
"""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "source/excavator_ppo/excavator_ppo/tasks/direct/excavator_ppo/excavator_ppo_env_cfg.py"
ENV = ROOT / "source/excavator_ppo/excavator_ppo/tasks/direct/excavator_ppo/excavator_ppo_env.py"
PPO = ROOT / "source/excavator_ppo/excavator_ppo/tasks/direct/excavator_ppo/agents/rsl_rl_ppo_cfg.py"
REGISTRY = ROOT / "source/excavator_ppo/excavator_ppo/tasks/direct/excavator_ppo/__init__.py"
EVALUATE = ROOT / "scripts/rsl_rl/evaluate.py"


def class_assignments(path: Path, class_name: str) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == class_name)
    values = {}
    for statement in node.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(statement.value)
                except (ValueError, TypeError):
                    pass
    return values


def test_shared_environment_contract():
    base = class_assignments(CFG, "ExcavatorPpoEnvCfg")
    assert base["observation_space"] == 261
    assert base["episode_length_s"] == 130.0
    assert base["track_num_stages"] == 6
    assert base["policy_action_dim"] == 6


def test_only_chassis_policy_has_two_actions():
    chassis = class_assignments(CFG, "ChassisOnlyEnvCfg")
    ungated = class_assignments(CFG, "UngatedJointEnvCfg")
    sage = class_assignments(CFG, "SageEnvCfg")
    assert (chassis["action_space"], chassis["policy_action_dim"], chassis["control_upper"]) == (2, 2, False)
    assert ungated["reward_gate_mode"] == "constant"
    assert sage["reward_gate_mode"] == "struggling"


def test_tasks_are_registered_under_paper_names():
    source = REGISTRY.read_text(encoding="utf-8")
    for task in ("chassis_only", "ungated_joint", "sage"):
        assert f'"{task}":' in source
    assert 'task_kwargs["rsl_rl_tuned_cfg_entry_point"]' in source
    assert "UngatedJointPPORunnerCfg" in source


def test_action_history_is_always_six_dimensional():
    source = ENV.read_text(encoding="utf-8")
    assert "self.actions = torch.zeros(self.num_envs, 6" in source
    assert "full_actions[:, :2] = actions" in source
    assert "self.pos_actions[:] = self.robot.data.default_joint_pos" in source


def test_reward_uses_unified_gate_and_keeps_true_g():
    source = ENV.read_text(encoding="utf-8")
    reward_source = source[source.index("def _get_rewards"):source.index("def _get_dones")]
    assert "self.g_ = struggling_intensity" in reward_source
    assert "reward_gate = torch.ones_like(struggling_intensity)" in reward_source
    # The measured signal may only appear in its computation/assignment, not
    # directly inside a gated reward term.
    assert "support_reward = reward_gate" in reward_source
    assert "support_lift_reward = reward_gate" in reward_source
    assert "support_forward_reward = reward_gate" in reward_source
    assert "backward_dampening = 1.0 - 0.5 * reward_gate" in reward_source
    assert "progress_deficit_penalty = -reward_gate" in reward_source


def test_default_ppo_budget_and_network_are_unchanged():
    values = class_assignments(PPO, "PPORunnerCfg")
    assert values["num_steps_per_env"] == 48
    assert values["max_iterations"] == 1500
    assert values["save_interval"] == 100
    source = PPO.read_text(encoding="utf-8")
    assert "actor_hidden_dims=[256, 128, 64]" in source
    assert "critic_hidden_dims=[256, 128, 64]" in source


def test_ungated_joint_uses_stable_exploration_profile():
    values = class_assignments(PPO, "UngatedJointPPORunnerCfg")
    assert values["num_steps_per_env"] == 96
    source = PPO.read_text(encoding="utf-8")
    tuning_source = source[source.index("class UngatedJointPPORunnerCfg"):]
    assert "init_noise_std=0.7" in tuning_source
    assert "entropy_coef=0.001" in tuning_source
    assert 'schedule="fixed"' in tuning_source
    assert "learning_rate=2.0e-4" in tuning_source
    assert "gamma=0.995" in tuning_source
    assert "normalize_advantage_per_mini_batch=True" in tuning_source


def test_training_logs_bucket_contact_diagnostics():
    source = ENV.read_text(encoding="utf-8")
    assert 'Metrics/bucket_contact_rate_50n' in source
    assert 'Metrics/bucket_contact_force_mean_n' in source
    assert 'Metrics/upper_action_rms' in source


def test_evaluation_selects_the_tuned_actor_critic_from_manifest():
    source = EVALUATE.read_text(encoding="utf-8")
    assert 'def _infer_agent_entry_point' in source
    assert 'manifest.get("tuning_profile") == "ungated_stable_v1"' in source
    assert 'return "rsl_rl_tuned_cfg_entry_point"' in source
    assert 'args_cli.agent = _infer_agent_entry_point(args_cli.checkpoint, args_cli.agent)' in source


def test_evaluation_protocol_is_separate_and_deterministic():
    source = EVALUATE.read_text(encoding="utf-8")
    assert "policy_module.act_inference" in source
    assert "policy_module.requires_grad_(False)" in source
    assert "env_cfg.terrain.terrain_generator.seed = args_cli.test_seed" in source
    assert "generator.manual_seed(args_cli.test_seed)" in source
    assert "_apply_fixed_scenarios(env.unwrapped)" in source
    assert "env_cfg.episode_length_s != 130.0" in source
    assert "only the first episode per environment is recorded" in source
    for outcome in ("success", "policy_tilt_failure", "timeout_incomplete", "invalid_edge_fall"):
        assert outcome in source


def test_evaluation_writes_required_csv_metrics():
    source = EVALUATE.read_text(encoding="utf-8")
    required_fields = (
        "method",
        "train_seed",
        "test_scene_id",
        "outcome",
        "excluded_from_success_denominator",
        "invalid_exclusion_reason",
        "return",
        "episode_length_s",
        "success_time_s",
        "max_forward_progress_m",
        "net_forward_progress_m",
        "path_length_xy_m",
        "roll_rms_deg",
        "tilt_detected",
        "non_struggling_contact_rate",
        "effective_contact_rate",
        "struggling_recovery_rate",
    )
    for field in required_fields:
        assert f'"{field}"' in source
    for terrain in ("random_rough", "pyramid_stairs", "wave", "discrete_obstacles"):
        assert f'"{terrain}":' in source
        for suffix in (
            "first_enter_time_s",
            "first_pass_time_s",
            "traversal_time_s",
            "residence_time_s",
        ):
            assert suffix in source
    assert '"diagnostic_metrics"' in source
    assert '"stage_metrics_valid_episodes"' in source
    assert "sum_sq_roll" in source
    assert "pose_sample_count" in source
    assert "roll = torch.atan2(torch.sin(roll), torch.cos(roll))" in source
    assert "sqrt(mean(roll_rad^2))" in source


def test_evaluation_denominator_exclusions_are_auditable():
    source = EVALUATE.read_text(encoding="utf-8")
    for reason in (
        "initial_settling_unstable",
        "lateral_terrain_edge_exit",
        "rear_terrain_edge_exit",
        "terrain_void_fall",
        "nonfinite_simulation_state",
        "edge_support_unavailable",
    ):
        assert reason in source
    for valid_failure in (
        "slow_or_incorrect_initial_turn",
        "tactical_reverse_without_timely_recovery",
        "obstacle_traversal_failure_or_stall",
        "policy_tilt_failure",
        "timeout_incomplete",
    ):
        assert valid_failure in source
    for protocol_term in (
        "bucket_outside_lateral_terrain",
        "bucket_lowered",
        "unsupported_edge_stall",
        "edge_stall_hold_steps",
    ):
        assert protocol_term in source
    assert '"all_episode_success_rate"' in source
    assert '"success / episodes, with no denominator exclusions"' in source
