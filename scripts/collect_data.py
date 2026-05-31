import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from tqdm import tqdm

from src.env import MahjongEnv, MahjongEnvConfig


def collect_games(num_games=100, output="data/games.npz"):
    cfg = MahjongEnvConfig(seed=42)
    env = MahjongEnv(cfg)
    encoder = env.encoder

    all_obs = []
    all_actions = []
    all_masks = []
    all_results = []

    for game_idx in tqdm(range(num_games), desc="Collecting games"):
        batch = env.reset()
        game_obs = []
        game_actions = []
        game_masks = []

        while not env.done():
            pid = batch["player_ids"][0]
            obs_tensor = batch["obs"][pid]
            mask = batch["mask"][pid]

            legal = env._env.get_observation(pid).legal_actions()
            action = np.random.choice(legal)
            action_id = action.encode()

            game_obs.append(obs_tensor.cpu().numpy())
            game_actions.append(action_id)
            game_masks.append(mask.cpu().numpy())

            pid_action = {pid: action}
            batch = env.step(pid_action)

        game_obs = np.array(game_obs)
        game_actions = np.array(game_actions)
        game_masks = np.array(game_masks)

        all_obs.append(game_obs)
        all_actions.append(game_actions)
        all_masks.append(game_masks)
        all_results.append(env.ranks())

    obs_all = np.concatenate(all_obs, axis=0)
    actions_all = np.concatenate(all_actions, axis=0)
    masks_all = np.concatenate(all_masks, axis=0)

    np.savez(output, obs=obs_all, actions=actions_all, masks=masks_all, results=np.array(all_results))
    print(f"Saved {len(obs_all)} steps to {output}")
    print(f"Obs shape: {obs_all.shape}")
    print(f"Action distribution: {np.bincount(actions_all, minlength=82)[:20]}")


if __name__ == "__main__":
    collect_games(num_games=500, output="data/games_500.npz")
