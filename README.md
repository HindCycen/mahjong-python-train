# mahjong-python-train

A mahjong AI training framework using **Behavioural Cloning (BC)** and **Proximal Policy Optimization (PPO)** with a Transformer-based policy network.

Built on [`riichienv`](https://github.com/NikkeTryHard/riichienv) — a fast, NumPy-based riichi mahjong environment.

## Features

- Transformer backbone (6-layer, 8-head) for policy and value networks
- Behavioural Cloning pretraining on Tenhou Phoenix game records
- PPO fine-tuning with self-play
- Interactive play mode (human vs. AI)
- GPU-accelerated training (`cuda` support)
- Download script for public Tenhou dataset (2009–2026)

## Requirements

- Python 3.11+
- PyTorch >= 2.0
- See `requirements.txt`

## Quick Start

```bash
pip install -r requirements.txt

# Download a year of Tenhou data (~820MB for 2021)
python scripts/download_data.py --years 2021

# Train with Behavioural Cloning
python scripts/train_bc.py --data data/tenhou --epochs 5

# Fine-tune with PPO
python scripts/train_ppo.py --load checkpoints/bc_latest.pt

# Play against the trained AI
python scripts/play.py --load checkpoints/ppo_latest.pt

# Interactive human vs. AI game
python scripts/interactive.py
```

### Data Download Options

```bash
# Download specific range
python scripts/download_data.py --years 2020-2024

# Download specific years
python scripts/download_data.py --years 2009,2010,2011
```

## Project Structure

```
configs/default.yaml         # Hyperparameters
scripts/
├── download_data.py         # Download Tenhou Phoenix data
├── train_bc.py              # Behavioural Cloning training
├── train_ppo.py             # PPO fine-tuning
├── play.py                  # Watch AI self-play
├── interactive.py           # Human vs. AI
├── evaluate.py              # Evaluate agent performance
├── consult.py               # AI advice for a given hand
├── collect_data.py          # Collect self-play training data
└── test_overfit.py          # Overfit test on a single batch
src/
├── env/
│   ├── encoder.py           # Observation encoder (7310-dim)
│   └── wrapper.py           # MahjongEnv wrapper around riichienv
├── model/
│   ├── backbone.py          # Transformer backbone
│   └── policy.py            # Actor-Critic heads
├── training/
│   ├── bc_trainer.py        # Behavioural Cloning trainer
│   ├── ppo_trainer.py       # PPO trainer
│   └── data_streamer.py     # Data streaming utilities
└── utils/
    └── config.py            # Config loading
```

## License

MIT
