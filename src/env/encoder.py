import numpy as np
import torch


class ObservationEncoder:
    NUM_TILES = 34
    NUM_PLAYERS = 4

    def encode_obs(self, obs, device="cpu"):
        ext = np.frombuffer(obs.encode_extended(), dtype=np.float32).copy()
        x = torch.from_numpy(ext).float().to(device)
        return x

    def encode_mask(self, obs, device="cpu"):
        mask = np.frombuffer(obs.mask(), dtype=np.uint8)
        mask = torch.from_numpy(mask.astype(np.float32)).to(device)
        return mask

    def encode(self, obs, device="cpu"):
        x = self.encode_obs(obs, device)
        mask = self.encode_mask(obs, device)
        return x, mask

    @property
    def obs_dim(self):
        return 7310

    @property
    def num_actions(self):
        return 82
