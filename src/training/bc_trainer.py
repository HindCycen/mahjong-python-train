import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class ReplayDataset(Dataset):
    def __init__(self, observations, actions, masks):
        self.obs = observations
        self.actions = actions
        self.masks = masks

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        return self.obs[idx], self.actions[idx], self.masks[idx]


class BCTrainer:
    def __init__(self, model, lr=1e-4, weight_decay=1e-5, device="cuda"):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = None

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def save_checkpoint(self, path, epoch, samples_seen, metrics=None):
        ckpt = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "samples_seen": samples_seen,
            "metrics": metrics or {},
        }
        if self.scheduler is not None:
            ckpt["scheduler"] = self.scheduler.state_dict()
        torch.save(ckpt, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if self.scheduler is not None and "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])
        return ckpt.get("epoch", 0), ckpt.get("samples_seen", 0), ckpt.get("metrics", {})

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0
        total_acc = 0
        total_samples = 0

        for obs, actions, masks in tqdm(dataloader, desc="BC Training"):
            obs = obs.to(self.device)
            actions = actions.to(self.device)
            masks = masks.to(self.device)

            logits, _ = self.model(obs, mask=masks)
            loss = F.cross_entropy(logits, actions)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            preds = logits.argmax(dim=-1)
            mask_ok = masks.gather(-1, actions.unsqueeze(-1)).squeeze(-1) > 0
            correct = (preds == actions) & mask_ok

            total_loss += loss.item() * len(actions)
            total_acc += correct.sum().item()
            total_samples += mask_ok.sum().item()

        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        avg_acc = total_acc / total_samples if total_samples > 0 else 0
        return avg_loss, avg_acc

    @torch.no_grad()
    def evaluate(self, dataloader):
        self.model.eval()
        total_loss = 0
        total_acc = 0
        total_samples = 0

        for obs, actions, masks in dataloader:
            obs = obs.to(self.device)
            actions = actions.to(self.device)
            masks = masks.to(self.device)

            logits, _ = self.model(obs, mask=masks)
            loss = F.cross_entropy(logits, actions)

            preds = logits.argmax(dim=-1)
            mask_ok = masks.gather(-1, actions.unsqueeze(-1)).squeeze(-1) > 0
            correct = (preds == actions) & mask_ok

            total_loss += loss.item() * len(actions)
            total_acc += correct.sum().item()
            total_samples += mask_ok.sum().item()

        avg_loss = total_loss / total_samples if total_samples > 0 else 0
        avg_acc = total_acc / total_samples if total_samples > 0 else 0
        return avg_loss, avg_acc
