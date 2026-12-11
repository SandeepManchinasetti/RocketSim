#!/usr/bin/env python3
"""Watch a trained PPO agent fly the local LunarLander.

Examples:
    python play.py                                   # best model, 5 rendered episodes
    python play.py --episodes 10 --headless          # score without a window
    python play.py --model runs/ppo/models/final_model.zip
"""

import argparse
import statistics
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

from lunar_lander import LunarLander


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path("runs/ppo/models/best/best_model.zip"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true",
                        help="Run without opening a window")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-episode-steps", type=int, default=1000,
                        help="Truncate episodes after N steps (matches training)")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"no model at {args.model}; run train.py first")

    env = gym.wrappers.TimeLimit(
        LunarLander(render_mode=None if args.headless else "human"),
        max_episode_steps=args.max_episode_steps,
    )
    model = PPO.load(args.model, device=args.device)

    returns = []
    for episode in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + episode)
        total = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
        print(f"episode {episode + 1}/{args.episodes}: return {total:+.1f}")

    env.close()
    print(f"mean return: {statistics.mean(returns):+.1f} (solution threshold: +200)")


if __name__ == "__main__":
    main()
