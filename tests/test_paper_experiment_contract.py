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


def test_ppo_budget_and_network_are_unchanged():
    values = class_assignments(PPO, "PPORunnerCfg")
    assert values["num_steps_per_env"] == 48
    assert values["max_iterations"] == 1500
    assert values["save_interval"] == 100
    source = PPO.read_text(encoding="utf-8")
    assert "actor_hidden_dims=[256, 128, 64]" in source
    assert "critic_hidden_dims=[256, 128, 64]" in source
