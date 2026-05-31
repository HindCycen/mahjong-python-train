import argparse
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from src.env import MahjongEnv, MahjongEnvConfig
from src.model import ActorCritic
from src.training.ppo_trainer import PPOTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", type=str, default=None, help="BC model to load")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/ppo_latest.pt")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--max_hours", type=float, default=0, help="Run limit in hours")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--episodes_per_iter", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = ActorCritic(input_dim=7310, num_actions=82)

    env = MahjongEnv(MahjongEnvConfig())
    trainer = PPOTrainer(model=model, lr=args.lr, device=device)

    start_iter = 0

    if args.resume:
        ckpt_path = Path(args.checkpoint)
        if ckpt_path.exists():
            start_iter, _ = trainer.load_checkpoint(str(ckpt_path))
            print(f"Resumed PPO from iteration {start_iter}")
        else:
            print(f"No checkpoint at {ckpt_path}, starting fresh")

    if args.load and start_iter == 0:
        load_path = Path(args.load)
        if load_path.exists():
            model.load_state_dict(torch.load(str(load_path), map_location=device))
            print(f"Loaded BC model from {args.load}")
        else:
            print(f"No BC model at {args.load}, training from scratch")

    max_seconds = args.max_hours * 3600 if args.max_hours > 0 else float("inf")
    start_time = time.time()
    all_stats = []

    for iteration in range(start_iter, args.iterations):
        iter_rewards = []
        total_steps = 0

        for ep in range(args.episodes_per_iter):
            rewards, steps = trainer.collect_episode(env, agent_pids=(0,))
            iter_rewards.append(rewards)
            total_steps += steps

        stats = trainer.update()
        all_stats.append(stats)

        avg_reward = np.mean(iter_rewards, axis=0)
        avg_rank_reward = np.mean([r[0] for r in iter_rewards])

        if (iteration + 1) % 10 == 0:
            elapsed_s = time.time() - start_time
            print(f"Iter {iteration+1}/{args.iterations} | "
                  f"Steps: {total_steps} | "
                  f"Avg reward: {avg_rank_reward:.1f} | "
                  f"Policy Loss: {stats['policy_loss']:.4f} | "
                  f"Value Loss: {stats['value_loss']:.4f} | "
                  f"Entropy: {stats['entropy']:.4f} | "
                  f"{elapsed_s/60:.1f}min")

        if (iteration + 1) % 50 == 0:
            trainer.save_checkpoint(str(args.checkpoint), iteration + 1)

        elapsed = time.time() - start_time
        if elapsed > max_seconds:
            trainer.save_checkpoint(str(args.checkpoint), iteration + 1)
            print(f"\nTime limit ({args.max_hours}h) reached at iter {iteration+1}")
            print("Resume with: python train_ppo.py --resume")
            return

    trainer.save_checkpoint(str(args.checkpoint), args.iterations)
    trainer.save("checkpoints/ppo_final.pt")
    print("PPO training complete!")

    if all_stats:
        final_loss = np.mean([s["policy_loss"] for s in all_stats[-10:]])
        print(f"Final avg policy loss (last 10): {final_loss:.4f}")

    env.close()


if __name__ == "__main__":
    main()
