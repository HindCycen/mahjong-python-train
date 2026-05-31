import sys
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from riichienv import RiichiEnv, Action, ActionType
from src.model import ActorCritic

# Tile ID range:  0-35=manzu, 36-71=pinzu, 72-107=souzu, 108-135=honors
# Red fives: 16(5mr), 52(5pr), 88(5sr) — always the first copy (tid % 4 == 0)
RED_FIVES = {16, 52, 88}

TILE_NAMES = {}
# manzu 0-35
for num in range(9):
    for c in range(4):
        tid = num * 4 + c
        TILE_NAMES[tid] = f"{num+1}m"
# pinzu 36-71
for num in range(9):
    for c in range(4):
        tid = 36 + num * 4 + c
        TILE_NAMES[tid] = f"{num+1}p"
# souzu 72-107
for num in range(9):
    for c in range(4):
        tid = 72 + num * 4 + c
        TILE_NAMES[tid] = f"{num+1}s"
# honors 108-135
HONOR_MAP = {0: "E", 1: "S", 2: "W", 3: "N", 4: "P", 5: "F", 6: "C"}
for hi in range(7):
    for c in range(4):
        tid = 108 + hi * 4 + c
        TILE_NAMES[tid] = HONOR_MAP[hi]

LABELS = ["You", "AI-L", "AI-O", "AI-R"]
WIND_NAMES = ["E", "S", "W", "N"]


def tn(tid):
    if tid in RED_FIVES:
        return TILE_NAMES.get(tid, "?").replace("5", "0")
    return TILE_NAMES.get(tid, f"?{tid}")


def fmt_tile(tid):
    if tid in RED_FIVES:
        return "0"
    name = TILE_NAMES.get(tid, "?")
    return name[0]


def tile_suit(tid):
    if tid < 36:
        return "m"
    if tid < 72:
        return "p"
    if tid < 108:
        return "s"
    return "z"


def tile_num(tid):
    if tid < 36:
        return tid // 4 + 1
    if tid < 72:
        return (tid - 36) // 4 + 1
    if tid < 108:
        return (tid - 72) // 4 + 1
    return tid  # honor, return raw for mapping


def format_hand(hand_ids, drawn_tile_id=None):
    tiles = list(hand_ids)
    if drawn_tile_id is not None and drawn_tile_id in tiles:
        tiles.remove(drawn_tile_id)

    tiles.sort()

    manzu = []
    pinzu = []
    souzu = []
    honors = []

    for tid in tiles:
        if tid in RED_FIVES:
            num = "0"
        elif tid < 36:
            num = str(tid // 4 + 1)
        elif tid < 72:
            num = str((tid - 36) // 4 + 1)
        elif tid < 108:
            num = str((tid - 72) // 4 + 1)
        else:
            hi = (tid - 108) // 4
            num = HONOR_MAP[hi]

        if tid < 36:
            manzu.append(num)
        elif tid < 72:
            pinzu.append(num)
        elif tid < 108:
            souzu.append(num)
        else:
            honors.append(num)

    result = ""
    if manzu:
        result += "".join(manzu) + "m"
    if pinzu:
        result += "".join(pinzu) + "p"
    if souzu:
        result += "".join(souzu) + "s"
    if honors:
        result += "".join(honors)

    if drawn_tile_id is not None:
        result += "-"
        if drawn_tile_id in RED_FIVES:
            result += "0"
        elif drawn_tile_id < 36:
            result += str(drawn_tile_id // 4 + 1)
        elif drawn_tile_id < 72:
            result += str((drawn_tile_id - 36) // 4 + 1)
        elif drawn_tile_id < 108:
            result += str((drawn_tile_id - 72) // 4 + 1)
        else:
            hi = (drawn_tile_id - 108) // 4
            result += HONOR_MAP[hi]

        if drawn_tile_id < 36:
            result += "m"
        elif drawn_tile_id < 72:
            result += "p"
        elif drawn_tile_id < 108:
            result += "s"

    return result


def round_str(env, obs):
    kyoku = obs.kyoku_index
    wind_idx = kyoku // 4
    wind = "東" if wind_idx == 0 else "南"
    round_num = kyoku % 4 + 1
    honba = env.honba

    seat_idx = (obs.player_id - env.oya + 4) % 4
    seat_wind = WIND_NAMES[seat_idx]
    round_wind = WIND_NAMES[wind_idx]

    return f"{wind}{round_num}局 {honba}本場 自風{seat_wind} 場風{round_wind}"


def show_board(env):
    s = env.scores()
    obs = env.get_observation(0)

    print()
    print("=" * 60)
    if obs is not None:
        print(f"  {round_str(env, obs)}  供託:{env.riichi_sticks}本")
        print(f"  ドラ: {', '.join(tn(d) for d in env.dora_indicators)}")
    print()

    for p in range(4):
        meld_s = ""
        for m in env.melds[p]:
            meld_s += "[" + "".join(tn(t) for t in m.tiles) + "]"
        marker = " <<< YOU" if p == 0 else ""
        riichi_mark = " R" if env.riichi_declared[p] else ""
        print(f"  [{p}] {LABELS[p]}{marker}{riichi_mark} {s[p]:>6}pt {meld_s}")

    print()

    for p in range(4):
        ds = [tn(t) for t in env.discards[p]]
        if ds:
            line = " ".join(f"{t:>2}" for t in ds)
            riichi_mark = " R" if env.riichi_declared[p] else ""
            print(f"    {LABELS[p]}{riichi_mark}: {line}")

    if obs is not None:
        print()
        print(f"  手牌: {format_hand(obs.hand, obs.drawn_tile)}")
        r = ""
        if obs.riichi_declared[0]:
            r = " [立直]"
        tenpai_str = " テンパイ" if obs.is_tenpai else ""
        print(f"  向聴:{tenpai_str}{r}")


def resolve_action(obs, cmd):
    legal = obs.legal_actions()
    cmd = cmd.strip().lower()
    shortcuts = {
        "p": ActionType.PASS, "pass": ActionType.PASS,
        "ron": ActionType.RON,
        "tsumo": ActionType.TSUMO, "hu": ActionType.TSUMO,
        "riichi": ActionType.RIICHI,
        "pon": ActionType.PON,
        "chi": ActionType.CHI,
    }
    if cmd in shortcuts:
        at = shortcuts[cmd]
        for a in legal:
            if a.action_type == at:
                return a
    if cmd.startswith("d "):
        try:
            tid = _tile_lookup(cmd[2:])
            for a in legal:
                if a.action_type == ActionType.DISCARD and a.tile == tid:
                    return a
        except Exception:
            pass
    if cmd.startswith("discard "):
        try:
            tid = _tile_lookup(cmd[8:])
            for a in legal:
                if a.action_type == ActionType.DISCARD and a.tile == tid:
                    return a
        except Exception:
            pass
    if cmd.isdigit():
        idx = int(cmd)
        if 0 <= idx < len(legal):
            return legal[idx]
    return None


def _tile_lookup(s):
    s = s.strip()
    special = {"5mr": 16, "5pr": 52, "5sr": 88, "0m": 16, "0p": 52, "0s": 88}
    if s in special:
        return special[s]
    suits = {"m": 0, "p": 36, "s": 72}
    honors = {"E": 108, "S": 112, "W": 116, "N": 120,
              "P": 124, "F": 128, "C": 132}
    if s in honors:
        return honors[s]
    num = int(s[0])
    base = suits[s[1]] + (num - 1) * 4
    return base


def load_model(path, device):
    raw = torch.load(path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model" in raw:
        state = raw["model"]
    else:
        state = raw
    m = ActorCritic(input_dim=7310, num_actions=82)
    m.load_state_dict(state)
    m.to(device).eval()
    return m


def ai_act(model, obs, device):
    with torch.no_grad():
        ext = np.frombuffer(obs.encode_extended(), dtype=np.float32).copy()
        mask = np.frombuffer(obs.mask(), dtype=np.uint8).copy()
        x = torch.from_numpy(ext).float().unsqueeze(0).to(device)
        m = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).to(device)
        logits, _ = model(x, mask=m)
        aid = logits.argmax(dim=-1).item()
        for a in obs.legal_actions():
            if a.encode() == aid:
                return a
        return obs.legal_actions()[0]


def play_game(model):
    device = "cuda" if torch.cuda.is_available() and model is not None else "cpu"
    env = RiichiEnv(game_mode="4p-red-half")

    while True:
        print("\n" + "#" * 60)
        print("  新游戏!")
        print("#" * 60)

        obs_dict = env.reset()
        while not env.done():
            if not obs_dict:
                obs_dict = _auto_advance(env)
                continue

            actions = {}
            for pid, obs in obs_dict.items():
                if pid == 0:
                    show_board(env)
                    legal = obs.legal_actions()
                    atypes = sorted(set(str(a.action_type).split(".")[-1] for a in legal))
                    print(f"  合法动作 ({len(legal)}): {', '.join(atypes)}")
                    for i, a in enumerate(legal):
                        name = tn(a.tile) if a.tile is not None else ""
                        cons = ",".join(tn(t) for t in a.consume_tiles) if a.consume_tiles else ""
                        extra = f" {name}" if name else ""
                        extra += f" [{cons}]" if cons else ""
                        print(f"    [{i:2d}] {str(a.action_type).split('.')[-1]}{extra}")
                    while True:
                        try:
                            cmd = input("  > ").strip()
                            act = resolve_action(obs, cmd)
                            if act is None:
                                print("  ? 无法解析，重新输入")
                                continue
                            actions[pid] = act
                            break
                        except (KeyboardInterrupt, EOFError):
                            print("  bye")
                            return
                else:
                    if model is not None:
                        actions[pid] = ai_act(model, obs, device)
                    else:
                        actions[pid] = random.choice(obs.legal_actions())
            obs_dict = env.step(actions)

        show_board(env)
        s = env.scores()
        r = list(env.ranks())
        print(f"\n  结果:")
        for p in range(4):
            em = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}.get(r[p], "")
            m = " <<" if p == 0 else ""
            print(f"    {LABELS[p]}: {s[p]}pt {em}{m}")

        if input("  再来一局? (y/n): ").lower() != "y":
            break

    env.close()


def _auto_advance(env, max_steps=50):
    for _ in range(max_steps):
        if env.done():
            return {}
        for cp in env.active_players:
            obs = env.get_observation(cp)
            if obs is None:
                continue
            legal = obs.legal_actions()
            if not legal:
                continue
            pass_act = next((a for a in legal if a.action_type == ActionType.PASS), legal[0])
            result = env.step({cp: pass_act})
            if result:
                return result
    return {}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--random", action="store_true")
    a = p.parse_args()

    if a.model:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = load_model(a.model, dev)
        print(f"Loaded: {a.model}")
    elif a.random:
        m = None
        print("Random opponents")
    else:
        paths = sorted(Path("checkpoints").glob("bc_epoch*.pt"))
        latest = str(paths[-1]) if paths else None
        if latest:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = load_model(latest, dev)
            print(f"Auto-loaded: {latest}")
        else:
            m = None
            print("No model found, random opponents")
    play_game(m)


if __name__ == "__main__":
    main()
