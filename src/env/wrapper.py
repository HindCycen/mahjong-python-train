from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from riichienv import RiichiEnv, Action, ActionType

from .encoder import ObservationEncoder


@dataclass
class MahjongEnvConfig:
    game_mode: str = "4p-red-half"
    seed: Optional[int] = None
    device: str = "cpu"


class MahjongEnv:
    def __init__(self, config: MahjongEnvConfig):
        self.cfg = config
        self._env = RiichiEnv(game_mode=config.game_mode, seed=config.seed)
        self.encoder = ObservationEncoder()
        self._device = config.device

    def reset(self):
        obs_dict = self._env.reset()
        batch = self._obs_dict_to_batch(obs_dict)
        return batch

    def step(self, actions: dict[int, Action]):
        obs_dict = self._env.step(actions)
        while not obs_dict and not self._env.done():
            obs_dict = self._auto_advance()
        batch = self._obs_dict_to_batch(obs_dict)
        return batch

    def _auto_advance(self):
        for pid in self._env.active_players:
            obs = self._env.get_observation(pid)
            if obs is None:
                continue
            mask = np.frombuffer(obs.mask(), dtype=np.uint8)
            legal = [j for j in range(82) if mask[j] > 0]
            if not legal:
                continue
            discards = [j for j in legal if j < 34]
            if discards:
                for t in obs.hand:
                    if self._tile_type(t) == discards[0]:
                        a = Action(ActionType.DISCARD, tile=t)
                        break
                else:
                    a = Action(ActionType.PASS, tile=0)
            else:
                a = Action(ActionType.PASS, tile=0)
            return self._env.step({pid: a})
        return {}

    @staticmethod
    def _tile_type(tid):
        if tid < 36:
            return tid // 4
        if tid < 72:
            return 9 + (tid - 36) // 4
        if tid < 108:
            return 18 + (tid - 72) // 4
        return 27 + (tid - 108) // 4

    def _obs_dict_to_batch(self, obs_dict):

        batch = {"obs": {}, "mask": {}, "player_ids": []}
        for pid, obs in obs_dict.items():
            x, mask = self.encoder.encode(obs, self._device)
            batch["obs"][pid] = x
            batch["mask"][pid] = mask
            batch["player_ids"].append(pid)

        if batch["player_ids"]:
            batch["obs_tensor"] = torch.stack([batch["obs"][pid] for pid in batch["player_ids"]])
            batch["mask_tensor"] = torch.stack([batch["mask"][pid] for pid in batch["player_ids"]])
            batch["player_ids_tensor"] = torch.tensor(batch["player_ids"], device=self._device)

        return batch

    def done(self):
        return self._env.done()

    def scores(self):
        return self._env.scores()

    def ranks(self):
        return list(self._env.ranks())

    @property
    def active_players(self):
        return list(self._env.active_players)

    @property
    def phase(self):
        return self._env.phase

    @property
    def obs_dim(self):
        return self.encoder.obs_dim

    @property
    def num_actions(self):
        return self.encoder.num_actions

    def make_action(self, action_type, tile=None, consume_tiles=None):
        return Action(action_type, tile=tile, consume_tiles=consume_tiles or [])

    def make_pass(self):
        return Action(ActionType.PASS)

    def make_discard(self, tile):
        return Action(ActionType.DISCARD, tile=tile)

    def close(self):
        del self._env


import torch
