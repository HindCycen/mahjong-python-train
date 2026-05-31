import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.model import ActorCritic
from src.env import MahjongEnv, MahjongEnvConfig


def play_interactive():
    import json
    from riichienv import ActionType

    model_path = input("Model path (blank for random agent): ").strip()
    model = None
    if model_path:
        model = ActorCritic(input_dim=7310, num_actions=82)
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()
        print("Model loaded!")

    cfg = MahjongEnvConfig(seed=0)
    env = MahjongEnv(cfg)

    while True:
        batch = env.reset()
        print("\n--- New Game ---")
        while not env.done():
            for pid in batch["player_ids"]:
                obs = env._env.get_observation(pid)
                legal = obs.legal_actions()
                action_types = {str(a.action_type) for a in legal}

                if pid == 0:
                    print(f"\nYour turn (Player {pid})")
                    print(f"  Hand: {obs.hand}")
                    print(f"  Legal actions: {len(legal)}")
                    print(f"  Action types: {action_types}")
                    print(f"  Dora: {obs.dora_indicators}")
                    print(f"  Scores: {obs.scores}")

                    for i, a in enumerate(legal):
                        print(f"    [{i}] {a} -> {json.loads(a.to_mjai())}")
                    choice = int(input("  Choose: "))
                    action = legal[choice]
                else:
                    if model is not None:
                        x, mask = env.encoder.encode(obs)
                        logits, _ = model(x.unsqueeze(0), mask.unsqueeze(0))
                        action_id = logits.argmax(dim=-1).item()
                        action = legal[0]
                        for a in legal:
                            if a.encode() == action_id:
                                action = a
                                break
                    else:
                        import random
                        action = random.choice(legal)

                batch = env.step({pid: action})

        print(f"\nFinal scores: {env.scores()}")
        print(f"Final ranks: {env.ranks()}")

        again = input("\nPlay again? (y/n): ")
        if again.lower() != "y":
            break


if __name__ == "__main__":
    play_interactive()
