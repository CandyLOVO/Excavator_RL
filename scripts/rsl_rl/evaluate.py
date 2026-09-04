"""Evaluate an ICRA experiment checkpoint and write paper-ready metrics."""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip
from paper_tasks import PAPER_TASKS, resolve_task  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate an excavator paper method with RSL-RL.")
parser.add_argument("--method", choices=tuple(PAPER_TASKS), required=True, help="ICRA paper method.")
parser.add_argument("--task", type=str, default=None, help="Optional explicit task; must match --method.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent configuration entry point."
)
parser.add_argument("--num_envs", type=int, default=64, help="Parallel evaluation environments.")
parser.add_argument("--episodes", type=int, default=100, help="Number of completed episodes to collect.")
parser.add_argument("--seed", type=int, default=0, help="Evaluation seed.")
parser.add_argument("--output", type=str, default=None, help="Output JSON path (default: beside checkpoint).")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
resolve_task(parser, args_cli)
if args_cli.checkpoint is None:
    parser.error("--checkpoint is required")
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
import excavator_ppo.tasks  # noqa: F401


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    checkpoint = retrieve_file_path(args_cli.checkpoint)
    env_cfg.log_dir = os.path.dirname(checkpoint)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs = env.get_observations()
    episode_returns = torch.zeros(args_cli.num_envs, device=env.unwrapped.device)
    episode_lengths = torch.zeros(args_cli.num_envs, device=env.unwrapped.device)
    g_sums = torch.zeros(args_cli.num_envs, device=env.unwrapped.device)
    g_active_steps = torch.zeros(args_cli.num_envs, device=env.unwrapped.device)
    records = []

    with torch.inference_mode():
        while len(records) < args_cli.episodes and simulation_app.is_running():
            actions = policy(obs)
            obs, rewards, dones, _ = env.step(actions)
            true_g = torch.where(dones.bool(), env.unwrapped.last_terminal_g, env.unwrapped.g_)
            episode_returns += rewards
            episode_lengths += 1
            g_sums += true_g
            g_active_steps += (true_g > 0.0).float()

            done_ids = torch.nonzero(dones, as_tuple=False).flatten()
            if len(done_ids) == 0:
                continue
            success = env.unwrapped.reached_goal[done_ids]
            for index, env_id in enumerate(done_ids.tolist()):
                length = max(float(episode_lengths[env_id].item()), 1.0)
                records.append({
                    "return": float(episode_returns[env_id].item()),
                    "length": int(episode_lengths[env_id].item()),
                    "success": bool(success[index].item()),
                    "g_mean": float(g_sums[env_id].item() / length),
                    "g_active_fraction": float(g_active_steps[env_id].item() / length),
                })
                if len(records) >= args_cli.episodes:
                    break
            episode_returns[done_ids] = 0.0
            episode_lengths[done_ids] = 0.0
            g_sums[done_ids] = 0.0
            g_active_steps[done_ids] = 0.0

    if not records:
        raise RuntimeError("Evaluation ended before any episode completed.")

    records = records[: args_cli.episodes]
    summary = {
        "method": args_cli.method,
        "task": args_cli.task,
        "seed": args_cli.seed,
        "checkpoint": os.path.abspath(checkpoint),
        "episodes": len(records),
        "success_rate": sum(item["success"] for item in records) / len(records),
        "mean_return": sum(item["return"] for item in records) / len(records),
        "mean_episode_length": sum(item["length"] for item in records) / len(records),
        "mean_g": sum(item["g_mean"] for item in records) / len(records),
        "mean_g_active_fraction": sum(item["g_active_fraction"] for item in records) / len(records),
        "per_episode": records,
    }
    output = args_cli.output or os.path.join(os.path.dirname(checkpoint), f"evaluation_seed_{args_cli.seed}.json")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_episode"}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
