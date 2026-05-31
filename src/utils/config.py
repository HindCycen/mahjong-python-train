import yaml
from dataclasses import dataclass, field


@dataclass
class TrainConfig:
    input_dim: int = 7310
    num_actions: int = 82
    embed_dim: int = 512
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    lr: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 256
    num_epochs: int = 10
    device: str = "cuda"
    game_mode: str = "4p-red-half"


def load_config(path: str) -> TrainConfig:
    with open(path) as f:
        data = yaml.safe_load(f)
    return TrainConfig(**data)
