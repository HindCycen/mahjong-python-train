import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import TransformerBackbone


class PolicyHead(nn.Module):
    def __init__(self, embed_dim: int, num_actions: int):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_actions)

    def forward(self, x, mask=None):
        logits = self.fc(x)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, float("-inf"))
        return logits


class ValueHead(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.fc = nn.Linear(embed_dim, 1)

    def forward(self, x):
        return self.fc(x).squeeze(-1)


class ActorCritic(nn.Module):
    def __init__(self, input_dim: int, num_actions: int, embed_dim: int = 512,
                 num_layers: int = 6, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.backbone = TransformerBackbone(
            input_dim=input_dim,
            embed_dim=embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.policy = PolicyHead(embed_dim, num_actions)
        self.value = ValueHead(embed_dim)

    def forward(self, x, mask=None):
        features = self.backbone(x)
        logits = self.policy(features, mask)
        value = self.value(features)
        return logits, value

    def act(self, x, mask=None, deterministic=False):
        logits, value = self.forward(x, mask)
        probs = F.softmax(logits, dim=-1)

        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = torch.multinomial(probs, 1).squeeze(-1)

        log_prob = F.log_softmax(logits, dim=-1)
        action_log_prob = log_prob.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * log_prob).sum(-1)

        return action, action_log_prob, entropy, value

    def evaluate_actions(self, x, mask, actions):
        logits, value = self.forward(x, mask)
        log_probs = F.log_softmax(logits, dim=-1)
        action_log_probs = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * log_probs).sum(-1)
        return action_log_probs, entropy, value
