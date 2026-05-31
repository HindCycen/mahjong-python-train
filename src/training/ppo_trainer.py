import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import numpy as np


class RolloutBuffer:
    def __init__(self, gamma=1.0, gae_lambda=0.95):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.masks = []
        self.dones = []
        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.masks.clear()
        self.dones.clear()

    def add(self, state, action, log_prob, reward, value, mask, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.masks.append(mask)
        self.dones.append(done)

    def compute_returns_and_advantages(self, last_value=0):
        rewards = torch.tensor(self.rewards, dtype=torch.float32)
        values = torch.tensor(self.values, dtype=torch.float32)
        dones = torch.tensor(self.dones, dtype=torch.float32)

        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)

        gae = 0
        next_value = last_value

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            else:
                next_non_terminal = 1.0 - dones[t]
                delta = rewards[t] + self.gamma * values[t + 1] * next_non_terminal - values[t]

            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        return returns, advantages

    def get_tensors(self, device="cuda"):
        states = torch.stack(self.states).to(device)
        actions = torch.tensor(self.actions, device=device)
        old_log_probs = torch.tensor(self.log_probs, device=device)
        masks = torch.stack(self.masks).to(device)
        return states, actions, old_log_probs, masks


class PPOTrainer:
    def __init__(self, model, lr=3e-5, clip_epsilon=0.2, value_coef=0.5,
                 entropy_coef=0.01, max_grad_norm=0.5, ppo_epochs=4,
                 gamma=1.0, gae_lambda=0.95, device="cuda"):
        self.model = model.to(device)
        self.device = device
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.buffer = RolloutBuffer(gamma=gamma, gae_lambda=gae_lambda)

    def collect_episode(self, env, agent_pids=(0,)):
        self.model.eval()
        batch = env.reset()
        steps = 0
        buffer_entries = {pid: [] for pid in agent_pids}

        with torch.no_grad():
            while not env.done() and steps < 1000:
                actions = {}
                for pid in batch["player_ids"]:
                    if pid in agent_pids:
                        obs_t = batch["obs"][pid].unsqueeze(0).to(self.device)
                        mask_t = batch["mask"][pid].unsqueeze(0).to(self.device)
                        logits, value = self.model(obs_t, mask=mask_t)
                        probs = F.softmax(logits, dim=-1)
                        dist = torch.distributions.Categorical(probs)
                        action_id = dist.sample()
                        log_prob = dist.log_prob(action_id)

                        legal = env._env.get_observation(pid).legal_actions()
                        action = legal[0]
                        for a in legal:
                            if a.encode() == action_id.item():
                                action = a
                                break

                        buffer_entries[pid].append((
                            batch["obs"][pid].cpu(),
                            action_id.item(),
                            log_prob.item(),
                            batch["mask"][pid].cpu(),
                        ))
                        value = value.cpu()
                    else:
                        import random
                        legal = env._env.get_observation(pid).legal_actions()
                        action = random.choice(legal)

                    actions[pid] = action

                batch = env.step(actions)
                steps += 1

        reward_map = {1: 30, 2: 10, 3: -10, 4: -30}
        ranks = env.ranks()

        for pid in agent_pids:
            final_reward = reward_map.get(ranks[pid] if pid < len(ranks) else 2, 0)
            entries = buffer_entries[pid]
            for obs, action_id, log_prob, mask in entries:
                self.buffer.add(obs, action_id, log_prob, final_reward, 0.0, mask, False)
            if entries:
                self.buffer.dones[-1] = True

        return [reward_map.get(r, 0) for r in ranks], steps

    def update(self):
        self.model.train()
        states, actions, old_log_probs, masks = self.buffer.get_tensors(self.device)

        returns, advantages = self.buffer.compute_returns_and_advantages()
        returns = returns.to(self.device)
        advantages = advantages.to(self.device)

        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0

        for _ in range(self.ppo_epochs):
            logits, values = self.model(states, mask=masks)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy()

            ratio = (new_log_probs - old_log_probs).exp()
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = F.mse_loss(values, returns)

            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += entropy.mean().item()

        self.buffer.clear()

        return {
            "policy_loss": total_policy_loss / self.ppo_epochs,
            "value_loss": total_value_loss / self.ppo_epochs,
            "entropy": total_entropy / self.ppo_epochs,
        }

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))

    def save_checkpoint(self, path, iteration, metrics=None):
        ckpt = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "iteration": iteration,
            "metrics": metrics or {},
        }
        torch.save(ckpt, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        return ckpt.get("iteration", 0), ckpt.get("metrics", {})
