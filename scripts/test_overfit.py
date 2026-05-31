import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from riichienv import RiichiEnv, Action, ActionType
from src.model.policy import ActorCritic
from src.env.encoder import ObservationEncoder

NUM_GAMES = 3
BATCH_SIZE = 128
EPOCHS = 300
LR = 1e-3
EMBED_DIM = 64
NUM_LAYERS = 2
NUM_HEADS = 2


def tile_to_tile_type(tile_id):
    if tile_id < 36:
        return tile_id // 4
    if tile_id < 72:
        return 9 + (tile_id - 36) // 4
    if tile_id < 108:
        return 18 + (tile_id - 72) // 4
    return 27 + (tile_id - 108) // 4


def collect_random_data(num_games, device="cpu"):
    env = RiichiEnv(game_mode="4p-red-half", seed=0)
    encoder = ObservationEncoder()
    all_x, all_mask, all_actions = [], [], []
    total_steps = 0

    for game_idx in range(num_games):
        obs_dict = env.reset()
        game_steps = 0
        while not env.done() and game_steps < 300:
            # If no obs, try to get it from env (internal transition just happened)
            if not obs_dict:
                for cp in env.active_players:
                    obs = env.get_observation(cp)
                    if obs is not None:
                        obs_dict = {cp: obs}
                        break
                if not obs_dict:
                    break

            # We have an observation: this is a decision point, always record it
            pid = list(obs_dict.keys())[0]
            obs = obs_dict[pid]

            x, mask = encoder.encode(obs, device)
            mask_np = mask.cpu().numpy()
            legal = [j for j in range(82) if mask_np[j] > 0]
            if not legal:
                break

            # Pick random discard (or pass if no discards available)
            discards = [j for j in legal if j < 34]
            if discards:
                action_idx = np.random.choice(discards)
            else:
                non_terminal = [j for j in legal if j not in (41, 42)]
                action_idx = np.random.choice(non_terminal) if non_terminal else legal[0]

            # Record this decision
            all_x.append(x.cpu().numpy())
            all_mask.append(mask_np)
            all_actions.append(action_idx)

            # Build action and step
            if action_idx < 34:
                for t in obs.hand:
                    if tile_to_tile_type(t) == action_idx:
                        a = Action(ActionType.DISCARD, tile=t)
                        break
                else:
                    a = Action(ActionType.PASS, tile=0)
            elif action_idx == 41:
                a = Action(ActionType.RON, tile=0)
            elif action_idx == 42:
                a = Action(ActionType.TSUMO, tile=0)
            elif action_idx == 43:
                a = Action(ActionType.PASS, tile=0)
            elif action_idx <= 36:
                a = Action(ActionType.CHI, tile=0)
            elif action_idx == 37:
                a = Action(ActionType.PON, tile=0)
            elif action_idx == 40:
                a = Action(ActionType.RIICHI, tile=0)
            else:
                a = Action(ActionType.PASS, tile=0)

            obs_dict = env.step({pid: a})
            game_steps += 1
            total_steps += 1

        print(f"  Game {game_idx}: {game_steps} steps, {sum(1 for _ in all_x)} recorded")

    x = torch.from_numpy(np.array(all_x)).float()
    mask = torch.from_numpy(np.array(all_mask)).float()
    actions = torch.tensor(all_actions, dtype=torch.long)
    print(f"Total: {len(all_x)} recorded steps")
    return x, mask, actions


def train(model, x, mask, actions, device="cpu"):
    dataset = TensorDataset(x, mask, actions)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for bx, bmask, ba in loader:
            bx, bmask, ba = bx.to(device), bmask.to(device), ba.to(device)
            logits, _ = model(bx, bmask)
            loss = criterion(logits, ba)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == ba).sum().item()
            total += bx.size(0)

        avg_loss = total_loss / total
        acc = correct / total
        best_loss = min(best_loss, avg_loss)

        if epoch <= 5 or (epoch <= 20 and epoch % 5 == 0) or epoch % 20 == 0:
            bar = "#" * int(acc * 40) + "." * (40 - int(acc * 40))
            print(f"  Epoch {epoch:3d} | loss={avg_loss:.4f} | acc={acc:.4f} |{bar}|")

    return best_loss


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Collecting {NUM_GAMES} random games...")
    x, mask, actions = collect_random_data(NUM_GAMES, device)
    n_steps = x.shape[0]

    encoder = ObservationEncoder()
    model = ActorCritic(
        input_dim=encoder.obs_dim,
        num_actions=encoder.num_actions,
        embed_dim=EMBED_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} params ({EMBED_DIM}d, {NUM_LAYERS}L, {NUM_HEADS}H)")
    print(f"Data: {n_steps} steps, {n_steps / n_params:.4f} steps/param")
    print()
    print("Training...")
    final_loss = train(model, x, mask, actions, device)

    print()
    print("=" * 50)
    print(f"Final loss: {final_loss:.6f}")
    if final_loss < 0.05:
        print("PASS: Model successfully overfitted (loss < 0.05)")
    else:
        print(f"WARN: loss could be lower ({final_loss:.4f})")
    print("=" * 50)


if __name__ == "__main__":
    main()
