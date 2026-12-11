#!/usr/bin/env python3
"""Train a PPO agent to land the rocket in lunar_lander.py.

The environment's reward already defines "learning from mistakes": it rewards
approaching the pad, moving slowly, and staying upright, penalizes fuel use,
and ends the episode with +100 for a soft landing or -100 for a crash. PPO
learns by raising the probability of actions that produced better-than-expected
returns.
"""

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from lunar_lander import LunarLander


def build_env(n_envs: int, seed: int, max_episode_steps: int) -> DummyVecEnv:
    # make_vec_env wraps each env in a Monitor so episode returns get logged.
    # TimeLimit matches the registered LunarLander-v3 and keeps evaluation bounded.
    return make_vec_env(
        lambda: gym.wrappers.TimeLimit(
            LunarLander(), max_episode_steps=max_episode_steps
        ),
        n_envs=n_envs,
        seed=seed,
        vec_env_cls=DummyVecEnv,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=1_000_000,
                        help="Training steps (additional steps when --resume is used)")
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-freq", type=int, default=50_000,
                        help="Evaluate every N environment steps")
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--checkpoint-freq", type=int, default=100_000,
                        help="Save a checkpoint every N environment steps")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/ppo"))
    parser.add_argument("--resume", type=Path, default=None,
                        help="Continue training from a saved .zip model")
    parser.add_argument("--device", default="cpu",
                        help="torch device: cpu, mps, cuda or auto")
    parser.add_argument("--max-episode-steps", type=int, default=1000,
                        help="Truncate episodes after N steps (matches LunarLander-v3)")
    args = parser.parse_args()

    model_dir = args.run_dir / "models"
    best_dir = model_dir / "best"
    checkpoint_dir = model_dir / "checkpoints"
    for path in (best_dir, checkpoint_dir, args.run_dir / "eval"):
        path.mkdir(parents=True, exist_ok=True)

    train_env = build_env(args.n_envs, args.seed, args.max_episode_steps)
    eval_env = build_env(1, args.seed + 10_000, args.max_episode_steps)

    # Callbacks fire once per vectorized step (= n_envs env steps), hence the division.
    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(best_dir),
            log_path=str(args.run_dir / "eval"),
            eval_freq=max(args.eval_freq // args.n_envs, 1),
            n_eval_episodes=args.eval_episodes,
            deterministic=True,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // args.n_envs, 1),
            save_path=str(checkpoint_dir),
            name_prefix="ppo_lunarlander",
            verbose=0,
        ),
    ]

    if args.resume is not None:
        model = PPO.load(
            args.resume,
            env=train_env,
            tensorboard_log=str(args.run_dir / "tb"),
            device=args.device,
        )
        target_timesteps = args.timesteps
        reset_num_timesteps = False
        print(f"resumed from {args.resume} at {model.num_timesteps} steps")
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            n_steps=512,
            batch_size=128,
            n_epochs=4,
            gamma=0.999,
            gae_lambda=0.98,
            ent_coef=0.01,
            learning_rate=3e-4,
            clip_range=0.2,
            tensorboard_log=str(args.run_dir / "tb"),
            device=args.device,
            verbose=0,
            seed=args.seed,
        )
        target_timesteps = args.timesteps
        reset_num_timesteps = True

    model.learn(
        total_timesteps=target_timesteps,
        callback=callbacks,
        reset_num_timesteps=reset_num_timesteps,
    )

    final_path = model_dir / "final_model"
    model.save(final_path)
    print(f"training done; final model: {final_path}.zip")
    print(f"best evaluated model: {best_dir / 'best_model.zip'}")


if __name__ == "__main__":
    main()
