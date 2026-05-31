import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from tqdm import tqdm

from src.env import MahjongEnv, MahjongEnvConfig
from src.model import ActorCritic


@torch.no_grad()
def evaluate(model_path: str, num_games: int = 100):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ActorCritic(input_dim=7310, num_actions=82)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    cfg = MahjongEnvConfig(seed=0)
    env = MahjongEnv(cfg)

    ranks = []
    scores = []

    for game_idx in tqdm(range(num_games), desc="Evaluating"):
        batch = env.reset()
        while not env.done():
            pid = batch["player_ids"][0]
            obs_tensor = batch["obs"][pid].unsqueeze(0)
            mask_tensor = batch["mask"][pid].unsqueeze(0)

            logits, _ = model(obs_tensor, mask=mask_tensor)
            action_id = logits.argmax(dim=-1).item()

            legal = env._env.get_observation(pid).legal_actions()
            action = legal[0]
            for a in legal:
                if a.encode() == action_id:
                    action = a
                    break

            batch = env.step({pid: action})

        ranks.append(env.ranks())
        scores.append(env.scores())

    ranks = np.array(ranks)
    avg_rank = ranks.mean()
    first_pct = (ranks == 1).mean() * 100
    last_pct = (ranks == 4).mean() * 100

    print(f"\nResults over {num_games} games:")
    print(f"  Average rank: {avg_rank:.3f}")
    print(f"  1st place: {first_pct:.1f}%")
    print(f"  4th place: {last_pct:.1f}%")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--games", type=int, default=100)
    args = parser.parse_args()
    evaluate(args.model, args.games)
