"""Deterministic, first-episode evaluation for the ICRA paper methods."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import types
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args  # isort: skip
from paper_tasks import PAPER_TASKS, resolve_task  # isort: skip


parser = argparse.ArgumentParser(description="Evaluate one frozen excavator checkpoint.")
parser.add_argument("--method", choices=tuple(PAPER_TASKS), required=True, help="Paper method to evaluate.")
parser.add_argument("--task", type=str, default=None, help="Optional explicit task; must match --method.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent configuration entry point."
)
parser.add_argument("--train_seed", "--train-seed", type=int, required=True, help="Checkpoint training seed.")
parser.add_argument("--test_seed", "--test-seed", type=int, required=True, help="Evaluation scenario seed.")
parser.add_argument("--episodes", type=int, default=100, help="Number of first episodes to record.")
parser.add_argument(
    "--num_envs",
    type=int,
    default=None,
    help="Parallel environments. Defaults to --episodes and must be at least --episodes.",
)
parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Output CSV path or directory. A summary JSON is written beside the CSV.",
)
parser.add_argument(
    "--settling_time",
    type=float,
    default=1.0,
    help="Initial zero-action landing/stabilization window in seconds.",
)
parser.add_argument(
    "--tilt_hold_time",
    type=float,
    default=0.5,
    help="Continuous tilt duration required for policy_tilt_failure.",
)
parser.add_argument("--contact_force_threshold", type=float, default=50.0, help="Bucket contact threshold in N.")
parser.add_argument("--struggling_threshold", type=float, default=0.5, help="Threshold defining a struggle event.")
parser.add_argument(
    "--edge_stall_margin_m",
    type=float,
    default=3.0,
    help="Lateral distance to the terrain edge within which unsupported bucket stalls are checked.",
)
parser.add_argument(
    "--edge_stall_hold_time",
    type=float,
    default=3.0,
    help="Continuous seconds required before an unsupported edge stall is excluded.",
)
parser.add_argument(
    "--edge_stall_progress_threshold",
    type=float,
    default=0.10,
    help="Maximum goal-direction velocity (m/s) considered stalled at a terrain edge.",
)
parser.add_argument(
    "--edge_stall_bucket_hang_below_root_m",
    type=float,
    default=0.35,
    help="Minimum bucket drop below the root (m) used to identify a lowered bucket.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
resolve_task(parser, args_cli)
if args_cli.checkpoint is None:
    parser.error("--checkpoint is required")


def _infer_agent_entry_point(checkpoint: str, requested_agent: str) -> str:
    """Select the PPO architecture recorded beside a local checkpoint.

    A tuned Always-on policy includes running-statistic modules for observation
    normalization.  Loading it with the paper-default actor-critic therefore
    fails strictly before evaluation begins.  The manifest is written by the
    training script, so it is the authoritative compatibility record.
    """

    if requested_agent != "rsl_rl_cfg_entry_point":
        return requested_agent
    try:
        manifest_path = Path(checkpoint).expanduser().resolve().parent / "params" / "run_manifest.json"
        with open(manifest_path, encoding="utf-8") as file:
            manifest = json.load(file)
    except (OSError, json.JSONDecodeError):
        return requested_agent
    if manifest.get("tuning_profile") == "ungated_stable_v1":
        print("[INFO] Detected ungated_stable_v1 checkpoint; using its tuned PPO configuration.")
        return "rsl_rl_tuned_cfg_entry_point"
    return requested_agent


args_cli.agent = _infer_agent_entry_point(args_cli.checkpoint, args_cli.agent)
if args_cli.episodes <= 0:
    parser.error("--episodes must be positive")
if args_cli.num_envs is None:
    args_cli.num_envs = args_cli.episodes
if args_cli.num_envs < args_cli.episodes:
    parser.error("--num_envs must be at least --episodes because only the first episode per environment is recorded")
if args_cli.settling_time <= 0.0 or args_cli.tilt_hold_time <= 0.0:
    parser.error("--settling_time and --tilt_hold_time must be positive")
if (
    args_cli.edge_stall_margin_m <= 0.0
    or args_cli.edge_stall_hold_time <= 0.0
    or args_cli.edge_stall_progress_threshold < 0.0
    or args_cli.edge_stall_bucket_hang_below_root_m <= 0.0
):
    parser.error("All edge-stall distances/times must be positive; the velocity threshold must be non-negative")
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
import excavator_ppo.tasks  # noqa: F401


OUTCOME_NAMES = {
    1: "success",
    2: "policy_tilt_failure",
    3: "timeout_incomplete",
    4: "invalid_edge_fall",
}
INVALID_REASON_NAMES = {
    0: "",
    1: "initial_settling_unstable",
    2: "lateral_terrain_edge_exit",
    3: "rear_terrain_edge_exit",
    4: "terrain_void_fall",
    5: "nonfinite_simulation_state",
    6: "edge_support_unavailable",
}
TERRAIN_COLUMNS = {
    "random_rough": 1,
    "pyramid_stairs": 2,
    "wave": 3,
    "discrete_obstacles": 4,
}
TRACK_STAGE_COLUMNS = {
    "flat_start": 0,
    **TERRAIN_COLUMNS,
    "flat_end": 5,
}


def _percentile(values: list[float], percentile: float) -> float:
    """Return a linearly interpolated percentile without a NumPy dependency."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _metric_stats(rows: list[dict], field: str) -> dict:
    values = [float(row[field]) for row in rows if math.isfinite(float(row[field]))]
    if not values:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "p95": float("nan"),
        }
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
        "p95": _percentile(values, 0.95),
    }


def _diagnostic_stats(rows: list[dict]) -> dict:
    fields = (
        "max_forward_progress_m",
        "net_forward_progress_m",
        "path_length_xy_m",
        "roll_rms_deg",
        "episode_length_s",
    )
    return {field: _metric_stats(rows, field) for field in fields}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _output_paths(checkpoint: str) -> tuple[Path, Path]:
    filename = f"evaluation_{args_cli.method}_train{args_cli.train_seed}_test{args_cli.test_seed}.csv"
    if args_cli.output is None:
        csv_path = Path(checkpoint).resolve().parent / filename
    else:
        requested = Path(args_cli.output).expanduser().resolve()
        csv_path = requested if requested.suffix.lower() == ".csv" else requested / filename
    return csv_path, csv_path.with_suffix(".summary.json")


def _validate_checkpoint_metadata(checkpoint: str) -> None:
    manifest_path = Path(checkpoint).resolve().parent / "params" / "run_manifest.json"
    if not manifest_path.exists():
        print(f"[WARN] No run manifest found beside checkpoint: {manifest_path}")
        return
    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("method") != args_cli.method:
        raise ValueError(
            f"Checkpoint method is {manifest.get('method')!r}, but --method is {args_cli.method!r}."
        )
    if int(manifest.get("seed")) != args_cli.train_seed:
        raise ValueError(
            f"Checkpoint training seed is {manifest.get('seed')}, but --train_seed is {args_cli.train_seed}."
        )


def _apply_fixed_scenarios(env) -> None:
    """Overwrite the first reset with method-independent seeded scenarios."""
    count = env.num_envs
    ids = torch.arange(count, dtype=torch.long, device=env.device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args_cli.test_seed)
    # One row per scene keeps scene i invariant even if a later run requests a
    # different total number of environments.
    samples = torch.rand((count, 5), generator=generator, dtype=torch.float32).to(env.device)

    def scale(values: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
        return lower + (upper - lower) * values

    raw_speed = scale(samples[:, 0], env.cfg.lin_vel_x_range[0], env.cfg.lin_vel_x_range[1])
    initial_x = scale(samples[:, 1], -0.4 * env.cfg.track_width, 0.4 * env.cfg.track_width)
    initial_y_offset = scale(
        samples[:, 2], -0.3 * env.cfg.track_section_length, 0.3 * env.cfg.track_section_length
    )
    heading = scale(samples[:, 3], env.cfg.heading_range[0], env.cfg.heading_range[1])
    initial_yaw = heading + scale(samples[:, 4], -0.5 * math.pi, 0.5 * math.pi)

    env.robot.reset(ids)
    joint_pos = env.robot.data.default_joint_pos[ids].clone()
    joint_vel = env.robot.data.default_joint_vel[ids].clone()
    env.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, ids)

    root_state = env.robot.data.default_root_state[ids].clone()
    root_state[:, :3] += env._terrain.env_origins[ids]
    root_state[:, 0] += initial_x
    root_state[:, 1] += initial_y_offset
    root_state[:, 2] += 0.05
    root_state[:, 3:7] = math_utils.quat_from_angle_axis(initial_yaw.unsqueeze(-1), env.up_dir).reshape(-1, 4)
    env.robot.write_root_state_to_sim(root_state, ids)

    env.commands.zero_()
    env.raw_lin_vel_cmd[:] = raw_speed
    env.commands[:, 0] = raw_speed
    env.commands[:, 1] = 0.0
    env.commands[:, 3] = heading
    env.yaws = heading.unsqueeze(1).clone()
    env.pos_actions[:] = env.robot.data.default_joint_pos[:, env._body_dof_idx]
    env.actions.zero_()
    env.last_actions.zero_()
    env.episode_length_buf.zero_()
    env.reset_terminated.zero_()
    env.reset_time_outs.zero_()
    env.reset_buf.zero_()
    env.stuck_counter.zero_()
    env.struggling_intensity.zero_()
    env.g_.zero_()
    env.reward_gate.zero_()
    env.last_terminal_g.zero_()
    env.last_body_forward_vel.zero_()
    env.base_link_lin_vel_b.zero_()
    env.root_link_vel_w.zero_()

    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(dt=env.physics_dt)
    env._update_heading_command()


class FirstEpisodeRecorder:
    """Runtime-only instrumentation; it does not change the training environment source."""

    def __init__(self, env, target_count: int):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.target_count = target_count
        self.dt = env.step_dt
        self.settling_steps = int(math.ceil(args_cli.settling_time / self.dt))
        self.landing_stable_steps = max(1, min(self.settling_steps, int(math.ceil(0.25 / self.dt))))
        self.tilt_hold_steps = max(1, int(math.ceil(args_cli.tilt_hold_time / self.dt)))
        self.edge_stall_hold_steps = max(1, int(math.ceil(args_cli.edge_stall_hold_time / self.dt)))
        # Match ExcavatorPpoEnv._get_dones exactly: timeout at max_episode_length - 1.
        self.max_steps = env.max_episode_length - 1

        self.record_mask = torch.arange(self.num_envs, device=self.device) < target_count
        self.completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.settling_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.return_sum = torch.zeros(self.num_envs, device=self.device)
        self.spawn_pos = env.robot.data.root_pos_w[:, :3].clone()
        _, _, spawn_yaw = math_utils.euler_xyz_from_quat(env.robot.data.root_quat_w.clone())
        self.spawn_yaw = spawn_yaw
        self.max_y = self.spawn_pos[:, 1].clone()
        self.final_pos = self.spawn_pos.clone()
        self.last_measured_pos = self.spawn_pos.clone()
        self.path_length_xy = torch.zeros(self.num_envs, device=self.device)
        self.initial_pos = self.spawn_pos.clone()
        self.initial_yaw = self.spawn_yaw.clone()
        self.initial_speed_command = env.raw_lin_vel_cmd.clone()
        self.initial_effective_speed_command = env.commands[:, 0].clone()
        self.initial_heading_command = env.commands[:, 3].clone()

        # The landing window precedes the measured 130 s episode. Suppress the
        # locomotion command so it cannot pre-charge g_ before policy control.
        env.raw_lin_vel_cmd[self.record_mask] = 0.0
        env.commands[self.record_mask, 0] = 0.0

        self.landing_stable_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.tilt_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.any_tilt = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.max_gravity_z = torch.full((self.num_envs,), -1.0, device=self.device)
        self.sum_sq_roll = torch.zeros(self.num_envs, device=self.device)
        self.pose_sample_count = torch.zeros(self.num_envs, device=self.device)

        stage_count = len(TRACK_STAGE_COLUMNS)
        self.stage_steps = torch.zeros(
            (self.num_envs, stage_count), dtype=torch.long, device=self.device
        )
        self.stage_first_enter_time = torch.full(
            (self.num_envs, stage_count), float("nan"), device=self.device
        )
        self.stage_first_pass_time = torch.full(
            (self.num_envs, stage_count), float("nan"), device=self.device
        )

        self.non_struggling_steps = torch.zeros(self.num_envs, device=self.device)
        self.non_struggling_contact_steps = torch.zeros(self.num_envs, device=self.device)
        self.contact_steps = torch.zeros(self.num_envs, device=self.device)
        self.effective_contact_steps = torch.zeros(self.num_envs, device=self.device)
        self.struggle_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.struggle_events = torch.zeros(self.num_envs, device=self.device)
        self.struggle_recoveries = torch.zeros(self.num_envs, device=self.device)
        self.outcome_code = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Only invalid episodes are excluded from the completion-rate denominator.
        # Keep a mutually exclusive reason so every exclusion is auditable.
        self.invalid_reason_code = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.edge_stall_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.edge_stall_detected = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.success_time = torch.full((self.num_envs,), float("nan"), device=self.device)
        self.records: list[dict] = []

        self._original_get_dones = env._get_dones
        self._original_get_rewards = env._get_rewards
        self._original_reset_idx = env._reset_idx
        env._get_dones = types.MethodType(self._get_dones, env)
        env._get_rewards = types.MethodType(self._get_rewards, env)
        env._reset_idx = types.MethodType(self._reset_idx, env)

    def _active(self) -> torch.Tensor:
        return self.record_mask & ~self.completed

    def _current_gravity_z(self, base_env) -> torch.Tensor:
        gravity_world = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, -1)
        return math_utils.quat_apply_inverse(base_env.robot.data.root_quat_w, gravity_world)[:, 2]

    def _get_dones(self, base_env) -> tuple[torch.Tensor, torch.Tensor]:
        active = self._active()
        original_terminated, original_truncated = self._original_get_dones()
        root_pos = base_env.robot.data.root_pos_w
        gravity_z = self._current_gravity_z(base_env)
        settling = active & (self.settling_count < self.settling_steps)
        policy_active = active & ~settling
        next_step = self.step_count + 1

        finite_state = (
            torch.isfinite(root_pos).all(dim=1)
            & torch.isfinite(base_env.robot.data.root_quat_w).all(dim=1)
            & torch.isfinite(base_env.robot.data.root_link_vel_w).all(dim=1)
            & torch.isfinite(base_env.robot.data.joint_pos).all(dim=1)
            & torch.isfinite(base_env.robot.data.joint_vel).all(dim=1)
            & torch.isfinite(gravity_z)
        )
        track_min_y = -0.5 * base_env.cfg.track_num_stages * base_env.cfg.track_section_length
        lateral_edge_exit = torch.abs(root_pos[:, 0]) > base_env.half_track_width
        rear_edge_exit = root_pos[:, 1] < track_min_y
        terrain_void_fall = root_pos[:, 2] < -5.0
        terminal_root_vel = base_env.robot.data.body_link_vel_w[:, 0, :3]
        target_yaw = base_env.commands[:, 3]
        terminal_progress_vel = (
            terminal_root_vel[:, 0] * torch.cos(target_yaw)
            + terminal_root_vel[:, 1] * torch.sin(target_yaw)
        )
        bucket_pos = base_env.robot.data.body_link_pos_w[:, base_env._bucket_body_idx[0], :]
        bucket_force = base_env._bucket_contact.data.net_forces_w[:, 0, 2].clamp(min=0.0)
        lateral_edge_distance = base_env.half_track_width - torch.abs(root_pos[:, 0])
        root_near_lateral_edge = (lateral_edge_distance >= 0.0) & (
            lateral_edge_distance <= args_cli.edge_stall_margin_m
        )
        bucket_outside_lateral_terrain = torch.abs(bucket_pos[:, 0]) > base_env.half_track_width
        bucket_lowered = bucket_pos[:, 2] < (
            root_pos[:, 2] - args_cli.edge_stall_bucket_hang_below_root_m
        )
        unsupported_edge_stall_now = (
            root_near_lateral_edge
            & bucket_outside_lateral_terrain
            & bucket_lowered
            & (bucket_force < args_cli.contact_force_threshold)
            & (terminal_progress_vel < args_cli.edge_stall_progress_threshold)
        )
        edge_support_unavailable = (
            policy_active
            & unsupported_edge_stall_now
            & (self.edge_stall_counter >= self.edge_stall_hold_steps)
        )
        stable_now = finite_state & (gravity_z <= -0.8) & (root_pos[:, 2] > -2.0)
        self.landing_stable_counter = torch.where(
            settling & stable_now,
            self.landing_stable_counter + 1,
            torch.where(settling, torch.zeros_like(self.landing_stable_counter), self.landing_stable_counter),
        )
        finishing_settle = settling & ((self.settling_count + 1) >= self.settling_steps)
        landing_invalid = finishing_settle & (self.landing_stable_counter < self.landing_stable_steps)
        invalid_reason = torch.zeros_like(self.invalid_reason_code)
        # Priority is deliberate: a non-finite state is a simulator failure;
        # otherwise preserve the first geometrically meaningful exclusion.
        invalid_reason = torch.where(~finite_state, 5, invalid_reason)
        invalid_reason = torch.where(finite_state & landing_invalid, 1, invalid_reason)
        invalid_reason = torch.where(
            finite_state & ~landing_invalid & lateral_edge_exit, 2, invalid_reason
        )
        invalid_reason = torch.where(
            finite_state & ~landing_invalid & ~lateral_edge_exit & rear_edge_exit, 3, invalid_reason
        )
        invalid_reason = torch.where(
            finite_state
            & ~landing_invalid
            & ~lateral_edge_exit
            & ~rear_edge_exit
            & terrain_void_fall,
            4,
            invalid_reason,
        )
        invalid_reason = torch.where(
            finite_state
            & ~landing_invalid
            & ~lateral_edge_exit
            & ~rear_edge_exit
            & ~terrain_void_fall
            & edge_support_unavailable,
            6,
            invalid_reason,
        )
        invalid = active & (invalid_reason != 0)
        self.invalid_reason_code = torch.where(invalid, invalid_reason, self.invalid_reason_code)

        final_flat_start_y = track_min_y + (base_env.cfg.track_num_stages - 1) * base_env.cfg.track_section_length
        success = policy_active & (root_pos[:, 1] >= final_flat_start_y) & ~invalid

        tilted = gravity_z > -0.3
        self.any_tilt |= policy_active & tilted
        count_tilt = policy_active & tilted & ~success & ~invalid
        self.tilt_counter = torch.where(count_tilt, self.tilt_counter + 1, torch.zeros_like(self.tilt_counter))
        tilt_failure = policy_active & (self.tilt_counter >= self.tilt_hold_steps) & ~success & ~invalid

        timeout = policy_active & (next_step >= self.max_steps) & ~success & ~invalid & ~tilt_failure
        self.outcome_code = torch.where(success, 1, self.outcome_code)
        self.outcome_code = torch.where(tilt_failure, 2, self.outcome_code)
        self.outcome_code = torch.where(timeout, 3, self.outcome_code)
        self.outcome_code = torch.where(invalid, 4, self.outcome_code)
        self.success_time = torch.where(success, next_step.float() * self.dt, self.success_time)

        terminated = torch.where(active, success | tilt_failure | invalid, original_terminated)
        truncated = torch.where(active, timeout, original_truncated)
        return terminated, truncated

    def _get_rewards(self, base_env) -> torch.Tensor:
        rewards = self._original_get_rewards()
        active = self._active()
        settling = active & (self.settling_count < self.settling_steps)
        measured = active & ~settling

        root_pos = base_env.robot.data.root_pos_w
        root_vel = base_env.root_link_vel_w
        gravity_z = self._current_gravity_z(base_env)
        bucket_force = base_env._bucket_contact.data.net_forces_w[:, 0, 2].clamp(min=0.0)
        contact = bucket_force >= args_cli.contact_force_threshold
        struggling = base_env.g_ >= args_cli.struggling_threshold
        non_struggling = base_env.g_ < args_cli.struggling_threshold

        target_yaw = base_env.commands[:, 3]
        progress_vel = root_vel[:, 0] * torch.cos(target_yaw) + root_vel[:, 1] * torch.sin(target_yaw)
        effective_contact = contact & struggling & ((progress_vel > 0.05) | (root_vel[:, 2] > 0.05))

        # This is not a general obstacle stall. It identifies a geometry-induced
        # invalid case: the root remains near a lateral edge while the lowered
        # bucket extends out of the finite terrain, so no vertical support point
        # exists for the attempted support-assisted turn.
        bucket_pos = base_env.robot.data.body_link_pos_w[:, base_env._bucket_body_idx[0], :]
        lateral_edge_distance = base_env.half_track_width - torch.abs(root_pos[:, 0])
        root_near_lateral_edge = (lateral_edge_distance >= 0.0) & (
            lateral_edge_distance <= args_cli.edge_stall_margin_m
        )
        bucket_outside_lateral_terrain = torch.abs(bucket_pos[:, 0]) > base_env.half_track_width
        bucket_lowered = bucket_pos[:, 2] < (
            root_pos[:, 2] - args_cli.edge_stall_bucket_hang_below_root_m
        )
        unsupported_edge_stall = (
            measured
            & root_near_lateral_edge
            & bucket_outside_lateral_terrain
            & bucket_lowered
            & ~contact
            & (progress_vel < args_cli.edge_stall_progress_threshold)
        )
        self.edge_stall_counter = torch.where(
            unsupported_edge_stall,
            self.edge_stall_counter + 1,
            torch.zeros_like(self.edge_stall_counter),
        )
        self.edge_stall_detected |= unsupported_edge_stall

        new_struggle = measured & struggling & ~self.struggle_active
        recovered = measured & self.struggle_active & (base_env.g_ < 0.1) & (progress_vel > 0.1)
        self.struggle_events += new_struggle.float()
        self.struggle_recoveries += recovered.float()
        self.struggle_active = torch.where(new_struggle, torch.ones_like(self.struggle_active), self.struggle_active)
        self.struggle_active = torch.where(recovered, torch.zeros_like(self.struggle_active), self.struggle_active)

        self.return_sum += rewards * measured.float()
        self.step_count += measured.long()
        measured_time = self.step_count.float() * self.dt
        xy_delta = torch.linalg.vector_norm(
            root_pos[:, :2] - self.last_measured_pos[:, :2], dim=1
        )
        self.path_length_xy += xy_delta * measured.float()
        self.final_pos = torch.where(measured.unsqueeze(1), root_pos[:, :3], self.final_pos)
        self.last_measured_pos = torch.where(
            measured.unsqueeze(1), root_pos[:, :3], self.last_measured_pos
        )
        self.max_y = torch.where(measured, torch.maximum(self.max_y, root_pos[:, 1]), self.max_y)
        self.max_gravity_z = torch.where(measured, torch.maximum(self.max_gravity_z, gravity_z), self.max_gravity_z)
        roll, _, _ = math_utils.euler_xyz_from_quat(base_env.robot.data.root_quat_w)
        roll = torch.atan2(torch.sin(roll), torch.cos(roll))
        self.sum_sq_roll += torch.square(roll) * measured.float()
        self.pose_sample_count += measured.float()

        section_length = base_env.cfg.track_section_length
        track_start = -0.5 * base_env.cfg.track_num_stages * section_length
        current_stage = torch.floor((root_pos[:, 1] - track_start) / section_length).long()
        for stage_name, column in TRACK_STAGE_COLUMNS.items():
            in_stage = measured & (current_stage == column)
            self.stage_steps[:, column] += in_stage.long()
            stage_lower_y = track_start + column * section_length
            stage_upper_y = (
                stage_lower_y
                if column == len(TRACK_STAGE_COLUMNS) - 1
                else stage_lower_y + section_length
            )
            entered = measured & (root_pos[:, 1] >= stage_lower_y)
            passed = measured & (root_pos[:, 1] >= stage_upper_y)
            self.stage_first_enter_time[:, column] = torch.where(
                entered & torch.isnan(self.stage_first_enter_time[:, column]),
                measured_time,
                self.stage_first_enter_time[:, column],
            )
            self.stage_first_pass_time[:, column] = torch.where(
                passed & torch.isnan(self.stage_first_pass_time[:, column]),
                measured_time,
                self.stage_first_pass_time[:, column],
            )
        self.non_struggling_steps += (measured & non_struggling).float()
        self.non_struggling_contact_steps += (measured & non_struggling & contact).float()
        self.contact_steps += (measured & contact).float()
        self.effective_contact_steps += (measured & effective_contact).float()

        self.settling_count += settling.long()
        finished_settling = settling & (self.settling_count >= self.settling_steps) & (self.outcome_code == 0)
        if torch.any(finished_settling):
            ids = torch.nonzero(finished_settling, as_tuple=False).flatten()
            base_env.raw_lin_vel_cmd[ids] = self.initial_speed_command[ids]
            base_env.commands[ids, 3] = self.initial_heading_command[ids]
            base_env.stuck_counter[ids] = 0.0
            base_env.struggling_intensity[ids] = 0.0
            base_env.g_[ids] = 0.0
            base_env.reward_gate[ids] = 0.0
            base_env.last_body_forward_vel[ids] = base_env.base_link_lin_vel_b[ids, 0]
            base_env.actions[ids] = 0.0
            base_env.last_actions[ids] = 0.0
            base_env.episode_length_buf[ids] = 0
            base_env._update_heading_command()

            self.initial_pos[ids] = root_pos[ids, :3]
            _, _, initial_yaw = math_utils.euler_xyz_from_quat(base_env.robot.data.root_quat_w[ids])
            self.initial_yaw[ids] = initial_yaw
            self.initial_effective_speed_command[ids] = base_env.commands[ids, 0]
            self.max_y[ids] = root_pos[ids, 1]
            self.final_pos[ids] = root_pos[ids, :3]
            self.last_measured_pos[ids] = root_pos[ids, :3]
            self.stage_first_enter_time[ids, 0] = 0.0
        return rewards

    @staticmethod
    def _ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator > 0.0 else float("nan")

    def _scenario_id(self, env_id: int) -> str:
        payload = {
            "test_seed": args_cli.test_seed,
            "env_id": env_id,
            "initial_pos": [round(float(value), 7) for value in self.initial_pos[env_id].tolist()],
            "initial_yaw": round(float(self.initial_yaw[env_id].item()), 7),
            "spawn_pos": [round(float(value), 7) for value in self.spawn_pos[env_id].tolist()],
            "spawn_yaw": round(float(self.spawn_yaw[env_id].item()), 7),
            "speed_command": round(float(self.initial_speed_command[env_id].item()), 7),
            "heading_command": round(float(self.initial_heading_command[env_id].item()), 7),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
        return f"test{args_cli.test_seed}_env{env_id:04d}_{digest}"

    def _build_record(self, base_env, env_id: int) -> dict:
        outcome = OUTCOME_NAMES[int(self.outcome_code[env_id].item())]
        invalid_reason = INVALID_REASON_NAMES[int(self.invalid_reason_code[env_id].item())]
        initial_y = float(self.initial_pos[env_id, 1].item())
        max_y = float(self.max_y[env_id].item())
        final_y = float(self.final_pos[env_id, 1].item())
        section_length = base_env.cfg.track_section_length
        track_start = -0.5 * base_env.cfg.track_num_stages * section_length

        record = {
            "method": args_cli.method,
            "train_seed": args_cli.train_seed,
            "test_seed": args_cli.test_seed,
            "test_scene_id": self._scenario_id(env_id),
            "env_id": env_id,
            "outcome": outcome,
            "excluded_from_success_denominator": outcome == "invalid_edge_fall",
            "invalid_exclusion_reason": invalid_reason,
            "edge_support_unavailable_detected": bool(self.edge_stall_detected[env_id].item()),
            "edge_support_unavailable_duration_s": float(self.edge_stall_counter[env_id].item() * self.dt),
            "return": float(self.return_sum[env_id].item()),
            "episode_length_steps": int(self.step_count[env_id].item()),
            "episode_length_s": float(self.step_count[env_id].item() * self.dt),
            "success_time_s": float(self.success_time[env_id].item()),
            "max_forward_progress_m": max(0.0, max_y - initial_y),
            "net_forward_progress_m": final_y - initial_y,
            "path_length_xy_m": float(self.path_length_xy[env_id].item()),
            "max_world_y_m": max_y,
            "final_x_m": float(self.final_pos[env_id, 0].item()),
            "final_y_m": final_y,
            "final_z_m": float(self.final_pos[env_id, 2].item()),
            "initial_x_m": float(self.initial_pos[env_id, 0].item()),
            "initial_y_m": initial_y,
            "initial_z_m": float(self.initial_pos[env_id, 2].item()),
            "initial_yaw_rad": float(self.initial_yaw[env_id].item()),
            "spawn_x_m": float(self.spawn_pos[env_id, 0].item()),
            "spawn_y_m": float(self.spawn_pos[env_id, 1].item()),
            "spawn_z_m": float(self.spawn_pos[env_id, 2].item()),
            "spawn_yaw_rad": float(self.spawn_yaw[env_id].item()),
            "speed_command_mps": float(self.initial_speed_command[env_id].item()),
            "effective_initial_speed_command_mps": float(
                self.initial_effective_speed_command[env_id].item()
            ),
            "heading_command_rad": float(self.initial_heading_command[env_id].item()),
            "tilt_detected": bool(self.any_tilt[env_id].item()),
            "policy_tilt_failure": outcome == "policy_tilt_failure",
            "max_gravity_body_z": float(self.max_gravity_z[env_id].item()),
            "roll_rms_rad": float(
                torch.sqrt(
                    self.sum_sq_roll[env_id] / self.pose_sample_count[env_id].clamp(min=1.0)
                ).item()
            ),
            "roll_rms_deg": math.degrees(
                float(
                    torch.sqrt(
                        self.sum_sq_roll[env_id]
                        / self.pose_sample_count[env_id].clamp(min=1.0)
                    ).item()
                )
            ),
            "non_struggling_contact_rate": self._ratio(
                float(self.non_struggling_contact_steps[env_id].item()),
                float(self.non_struggling_steps[env_id].item()),
            ),
            "effective_contact_rate": self._ratio(
                float(self.effective_contact_steps[env_id].item()),
                float(self.contact_steps[env_id].item()),
            ),
            "struggling_recovery_rate": self._ratio(
                float(self.struggle_recoveries[env_id].item()),
                float(self.struggle_events[env_id].item()),
            ),
            "struggling_event_count": int(self.struggle_events[env_id].item()),
            "struggling_recovery_count": int(self.struggle_recoveries[env_id].item()),
        }
        furthest_stage = "before_track"
        for stage_name, column in TRACK_STAGE_COLUMNS.items():
            lower_y = track_start + column * section_length
            upper_y = (
                lower_y if column == len(TRACK_STAGE_COLUMNS) - 1 else lower_y + section_length
            )
            entered = max_y >= lower_y
            passed = max_y >= upper_y
            record[f"{stage_name}_entered"] = entered
            record[f"{stage_name}_passed"] = passed
            enter_time = float(self.stage_first_enter_time[env_id, column].item())
            pass_time = float(self.stage_first_pass_time[env_id, column].item())
            record[f"{stage_name}_first_enter_time_s"] = enter_time
            record[f"{stage_name}_first_pass_time_s"] = pass_time
            record[f"{stage_name}_traversal_time_s"] = (
                pass_time - enter_time
                if math.isfinite(enter_time) and math.isfinite(pass_time)
                else float("nan")
            )
            record[f"{stage_name}_residence_time_s"] = float(
                self.stage_steps[env_id, column].item() * self.dt
            )
            if entered:
                furthest_stage = stage_name
        record["furthest_stage_reached"] = furthest_stage
        record["terminal_stage"] = next(
            (
                stage_name
                for stage_name, column in TRACK_STAGE_COLUMNS.items()
                if track_start + column * section_length
                <= final_y
                < track_start + (column + 1) * section_length
            ),
            "outside_track",
        )
        return record

    def _reset_idx(self, base_env, env_ids) -> None:
        if env_ids is None:
            env_ids = base_env.robot._ALL_INDICES
        finished_ids = env_ids[self.record_mask[env_ids] & ~self.completed[env_ids]]
        for env_id in finished_ids.tolist():
            code = int(self.outcome_code[env_id].item())
            if code == 0:
                raise RuntimeError(f"Environment {env_id} reset without an evaluation outcome.")
            self.records.append(self._build_record(base_env, env_id))
        self.completed[finished_ids] = True
        self.edge_stall_counter[finished_ids] = 0
        self._original_reset_idx(env_ids)

    def policy_actions(self, policy, obs) -> torch.Tensor:
        actions = policy(obs)
        inactive = self.completed | (self.settling_count < self.settling_steps)
        actions[inactive] = 0.0
        return actions


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg: RslRlBaseRunnerCfg):
    checkpoint = retrieve_file_path(args_cli.checkpoint)
    _validate_checkpoint_metadata(checkpoint)
    frozen_checkpoint_hash = _sha256(checkpoint)

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.test_seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = args_cli.device if args_cli.device is not None else agent_cfg.device
    if env_cfg.episode_length_s != 130.0:
        raise ValueError(f"Paper evaluation requires the training horizon of 130 s, got {env_cfg.episode_length_s} s.")
    if env_cfg.terrain.terrain_generator is None:
        raise ValueError("Paper evaluation requires the configured generated composite terrain.")
    env_cfg.terrain.terrain_generator.seed = args_cli.test_seed

    env_cfg.log_dir = os.path.dirname(checkpoint)
    gym_env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)
    _apply_fixed_scenarios(env.unwrapped)
    recorder = FirstEpisodeRecorder(env.unwrapped, args_cli.episodes)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint, load_optimizer=False)
    runner.eval_mode()
    policy_module = runner.alg.policy
    policy_module.requires_grad_(False)
    policy = policy_module.act_inference

    obs = env.get_observations()
    with torch.inference_mode():
        while len(recorder.records) < args_cli.episodes and simulation_app.is_running():
            actions = recorder.policy_actions(policy, obs)
            obs, _, _, _ = env.step(actions)

    if len(recorder.records) != args_cli.episodes:
        raise RuntimeError(
            f"Evaluation stopped after {len(recorder.records)}/{args_cli.episodes} complete first episodes."
        )
    recorder.records.sort(key=lambda row: row["env_id"])
    if _sha256(checkpoint) != frozen_checkpoint_hash:
        raise RuntimeError("Checkpoint changed during evaluation; refusing to write a result for a non-frozen model.")

    csv_path, summary_path = _output_paths(checkpoint)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(recorder.records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(recorder.records)

    counts = {outcome: sum(row["outcome"] == outcome for row in recorder.records) for outcome in OUTCOME_NAMES.values()}
    invalid_reason_counts = {
        reason: sum(row["invalid_exclusion_reason"] == reason for row in recorder.records)
        for reason in INVALID_REASON_NAMES.values()
        if reason
    }
    valid_rows = [row for row in recorder.records if not row["excluded_from_success_denominator"]]
    diagnostic_summary = {
        "all_episodes": _diagnostic_stats(recorder.records),
        "valid_episodes": _diagnostic_stats(valid_rows),
        "by_outcome": {
            outcome: _diagnostic_stats(
                [row for row in recorder.records if row["outcome"] == outcome]
            )
            for outcome in OUTCOME_NAMES.values()
        },
    }
    terminal_stage_counts_by_outcome = {
        outcome: {
            stage_name: sum(
                row["outcome"] == outcome and row["terminal_stage"] == stage_name
                for row in recorder.records
            )
            for stage_name in (*TRACK_STAGE_COLUMNS.keys(), "outside_track")
        }
        for outcome in OUTCOME_NAMES.values()
    }
    furthest_stage_counts_by_outcome = {
        outcome: {
            stage_name: sum(
                row["outcome"] == outcome and row["furthest_stage_reached"] == stage_name
                for row in recorder.records
            )
            for stage_name in (*TRACK_STAGE_COLUMNS.keys(), "before_track")
        }
        for outcome in OUTCOME_NAMES.values()
    }
    stage_summary = {}
    for stage_name in TRACK_STAGE_COLUMNS:
        entered_rows = [row for row in valid_rows if row[f"{stage_name}_entered"]]
        passed_rows = [row for row in valid_rows if row[f"{stage_name}_passed"]]
        stage_summary[stage_name] = {
            "entered_count": len(entered_rows),
            "entered_rate": len(entered_rows) / len(valid_rows) if valid_rows else float("nan"),
            "passed_count": len(passed_rows),
            "passed_rate": len(passed_rows) / len(valid_rows) if valid_rows else float("nan"),
            "first_enter_time_s": _metric_stats(entered_rows, f"{stage_name}_first_enter_time_s"),
            "first_pass_time_s": _metric_stats(passed_rows, f"{stage_name}_first_pass_time_s"),
            "traversal_time_s": _metric_stats(passed_rows, f"{stage_name}_traversal_time_s"),
            "residence_time_s": _metric_stats(entered_rows, f"{stage_name}_residence_time_s"),
            "terminal_count": sum(row["terminal_stage"] == stage_name for row in valid_rows),
            "furthest_reached_count": sum(
                row["furthest_stage_reached"] == stage_name for row in valid_rows
            ),
        }
    valid_total = args_cli.episodes - counts["invalid_edge_fall"]
    completion_rate = counts["success"] / valid_total if valid_total else float("nan")
    all_episode_success_rate = counts["success"] / args_cli.episodes
    timeout_rate = counts["timeout_incomplete"] / valid_total if valid_total else float("nan")
    tilt_failure_rate = counts["policy_tilt_failure"] / valid_total if valid_total else float("nan")
    summary = {
        "method": args_cli.method,
        "checkpoint": os.path.abspath(checkpoint),
        "checkpoint_sha256": frozen_checkpoint_hash,
        "train_seed": args_cli.train_seed,
        "test_seed": args_cli.test_seed,
        "episodes": args_cli.episodes,
        "valid_episodes": valid_total,
        "horizon_s": env.unwrapped.cfg.episode_length_s,
        "success_world_y_m": (
            -0.5 * env.unwrapped.cfg.track_num_stages * env.unwrapped.cfg.track_section_length
            + (env.unwrapped.cfg.track_num_stages - 1) * env.unwrapped.cfg.track_section_length
        ),
        "deterministic_mean_actions": True,
        "scenario_protocol": "rowwise_cpu_generator_v1",
        "terrain_seed": args_cli.test_seed,
        "settling_time_s": args_cli.settling_time,
        "landing_stability_required_s": recorder.landing_stable_steps * recorder.dt,
        "tilt_hold_time_s": args_cli.tilt_hold_time,
        "contact_force_threshold_n": args_cli.contact_force_threshold,
        "struggling_threshold": args_cli.struggling_threshold,
        "edge_support_unavailable_protocol": {
            "edge_margin_m": args_cli.edge_stall_margin_m,
            "continuous_hold_time_s": args_cli.edge_stall_hold_time,
            "max_goal_direction_speed_mps": args_cli.edge_stall_progress_threshold,
            "bucket_drop_below_root_m": args_cli.edge_stall_bucket_hang_below_root_m,
            "requires": "root near lateral edge; lowered bucket outside terrain; no vertical bucket support; no goal progress",
        },
        "outcome_counts": counts,
        "completion_rate": completion_rate,
        "all_episode_success_rate": all_episode_success_rate,
        "average_passage_distance_m_valid": diagnostic_summary["valid_episodes"][
            "max_forward_progress_m"
        ]["mean"],
        "average_passage_distance_m_all": diagnostic_summary["all_episodes"][
            "max_forward_progress_m"
        ]["mean"],
        "timeout_incomplete_rate": timeout_rate,
        "policy_tilt_failure_rate": tilt_failure_rate,
        "invalid_edge_fall_count": counts["invalid_edge_fall"],
        "invalid_exclusion_reason_counts": invalid_reason_counts,
        "diagnostic_metrics": diagnostic_summary,
        "stage_metrics_valid_episodes": stage_summary,
        "terminal_stage_counts_by_outcome": terminal_stage_counts_by_outcome,
        "furthest_stage_counts_by_outcome": furthest_stage_counts_by_outcome,
        "denominator_exclusion_policy": {
            "excluded": [
                "initial_settling_unstable",
                "lateral_terrain_edge_exit",
                "rear_terrain_edge_exit",
                "terrain_void_fall",
                "nonfinite_simulation_state",
                "edge_support_unavailable",
            ],
            "not_excluded": [
                "slow_or_incorrect_initial_turn",
                "tactical_reverse_without_timely_recovery",
                "obstacle_traversal_failure_or_stall",
                "persistent_off-heading_motion",
                "policy_tilt_failure",
                "timeout_incomplete",
            ],
        },
        "metric_definitions": {
            "completion_rate": "success / (episodes - invalid_edge_fall)",
            "all_episode_success_rate": "success / episodes, with no denominator exclusions",
            "timeout_incomplete_rate": "timeout_incomplete / valid_episodes",
            "policy_tilt_failure_rate": "policy_tilt_failure / valid_episodes",
            "non_struggling_contact_rate": (
                "bucket-contact steps while g_ < struggling_threshold / steps with g_ < struggling_threshold"
            ),
            "effective_contact_rate": (
                "contact steps with g_ >= struggling_threshold and forward>0.05m/s or lift>0.05m/s / all contact steps"
            ),
            "struggling_recovery_rate": (
                "struggle events later reaching g_ < 0.1 with forward speed > 0.1m/s / struggle events"
            ),
            "max_forward_progress_m": "furthest world-y reached minus post-settling initial world-y",
            "net_forward_progress_m": "terminal world-y minus post-settling initial world-y",
            "path_length_xy_m": "accumulated planar root displacement during policy control",
            "roll_rms_deg": "root roll RMS over policy-control samples: sqrt(mean(roll_rad^2)), converted to degrees",
            "stage_traversal_time_s": "first passage time minus first entry time; NaN if not passed",
            "stage_residence_time_s": "total measured time whose root position lies within the stage",
        },
        "csv": str(csv_path),
    }
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, allow_nan=True)
        file.write("\n")

    print(f"Completion rate:          {completion_rate:.6f} ({counts['success']}/{valid_total})")
    print(
        f"All-episode success rate: {all_episode_success_rate:.6f} "
        f"({counts['success']}/{args_cli.episodes})"
    )
    print(f"Timeout incomplete rate: {timeout_rate:.6f} ({counts['timeout_incomplete']}/{valid_total})")
    print(f"Policy tilt failure rate: {tilt_failure_rate:.6f} ({counts['policy_tilt_failure']}/{valid_total})")
    valid_diagnostics = diagnostic_summary["valid_episodes"]
    print(
        "Mean max progress:         "
        f"{valid_diagnostics['max_forward_progress_m']['mean']:.6f} m"
    )
    print(
        "Mean planar path length:   "
        f"{valid_diagnostics['path_length_xy_m']['mean']:.6f} m"
    )
    print(
        "Mean episode roll RMS:    "
        f"{valid_diagnostics['roll_rms_deg']['mean']:.6f} deg"
    )
    print(f"Invalid edge/fall count:  {counts['invalid_edge_fall']}")
    for reason, count in invalid_reason_counts.items():
        if count:
            print(f"  - {reason}: {count}")
    print(f"Per-episode CSV:          {csv_path}")
    print(f"Summary JSON:             {summary_path}")
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
