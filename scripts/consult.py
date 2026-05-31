import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import random as rnd
from riichienv import RiichiEnv, Action

from src.model import ActorCritic

RED_FIVES = {16, 52, 88}
TILE_NAMES = {}
for num in range(9):
    for c in range(4):
        TILE_NAMES[num * 4 + c] = f"{num+1}m"
for num in range(9):
    for c in range(4):
        TILE_NAMES[36 + num * 4 + c] = f"{num+1}p"
for num in range(9):
    for c in range(4):
        TILE_NAMES[72 + num * 4 + c] = f"{num+1}s"
HONOR_MAP = {0: "E", 1: "S", 2: "W", 3: "N", 4: "P", 5: "F", 6: "C"}
for hi in range(7):
    for c in range(4):
        TILE_NAMES[108 + hi * 4 + c] = HONOR_MAP[hi]
WIND_NAMES = ["E", "S", "W", "N"]

ALL_TILES_MJAI = []
for suit, base, red in [("m", 0, "5mr"), ("p", 36, "5pr"), ("s", 72, "5sr")]:
    for num in range(1, 10):
        for c in range(4):
            ALL_TILES_MJAI.append(red if num == 5 and c == 0 else f"{num}{suit}")
for hi, name in enumerate(["E", "S", "W", "N", "P", "F", "C"]):
    for _ in range(4):
        ALL_TILES_MJAI.append(name)


def tn(tid):
    if tid in RED_FIVES:
        return TILE_NAMES[tid].replace("5", "0")
    return TILE_NAMES.get(tid, f"?{tid}")


def parse_hand(s):
    parts = s.strip().split("-")
    hand_str = parts[0]
    tiles, buf = [], []
    for c in hand_str:
        if c.isdigit() or c == "0":
            buf.append(c)
        elif c in "mps":
            for d in buf:
                tiles.append(d + c)
            buf = []
        else:
            if buf: buf = []
            tiles.append(c)
    if buf: tiles.extend(buf)
    return tiles


def format_hand(hand_ids, drawn_tile_id=None):
    tlist = list(hand_ids)
    if drawn_tile_id is not None and drawn_tile_id in tlist:
        tlist.remove(drawn_tile_id)
    def tkey(t):
        return (t // 36, (t % 36) // 4 if t < 108 else (t - 108) // 4, t % 4)
    tlist.sort(key=tkey)
    groups = {"m": [], "p": [], "s": [], "z": []}
    for t in tlist:
        n = "0" if t in RED_FIVES else (
            str(t // 4 + 1) if t < 36 else
            str((t - 36) // 4 + 1) if t < 72 else
            str((t - 72) // 4 + 1) if t < 108 else
            HONOR_MAP[(t - 108) // 4])
        suit = "m" if t < 36 else "p" if t < 72 else "s" if t < 108 else "z"
        groups[suit].append(n)
    r = ""
    for suit in "mps":
        if groups[suit]: r += "".join(groups[suit]) + suit
    if groups["z"]: r += "".join(groups["z"])
    if drawn_tile_id is not None:
        dt = drawn_tile_id
        dn = "0" if dt in RED_FIVES else (
            str(dt // 4 + 1) if dt < 36 else
            str((dt - 36) // 4 + 1) if dt < 72 else
            str((dt - 72) // 4 + 1) if dt < 108 else
            HONOR_MAP[(dt - 108) // 4])
        ds = "m" if dt < 36 else "p" if dt < 72 else "s" if dt < 108 else ""
        r += f"-{dn}{ds}" if ds else f"-{dn}"
    return r


def run_model(model, env, pid, device):
    obs = env.get_observation(pid)
    if obs is None:
        return None, None, None
    ext = np.frombuffer(obs.encode_extended(), dtype=np.float32).copy()
    mask_np = np.frombuffer(obs.mask(), dtype=np.uint8).copy()
    x = torch.from_numpy(ext).float().unsqueeze(0).to(device)
    m = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, value = model(x, mask=m)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    return probs, value.item(), obs


def show_board(env, pid):
    obs = env.get_observation(pid)
    if obs is None:
        print(f"  得分: {env.scores()}  供託: {env.riichi_sticks}")
        return
    kyoku = obs.kyoku_index
    rnum = kyoku % 4 + 1
    wname = "東" if kyoku // 4 == 0 else "南"
    seat = (pid - env.oya + 4) % 4
    s = env.scores()
    print(f"  {wname}{rnum}局 {env.honba}本場 | "
          f"自風{WIND_NAMES[seat]} 場風{WIND_NAMES[kyoku // 4]} | 供託:{env.riichi_sticks}本")
    print(f"  ドラ: {' '.join(tn(d) for d in env.dora_indicators)}")
    for p in range(4):
        meld_s = "".join(f"[{''.join(tn(t) for t in m.tiles)}]" for m in env.melds[p])
        riichi_mark = " R" if env.riichi_declared[p] else ""
        print(f"  P{p}: {s[p]:>6}pt{riichi_mark}{meld_s}")
    for p in range(4):
        ds = [tn(t) for t in env.discards[p]]
        if ds: print(f"    P{p}: {' '.join(f'{t:<2}' for t in ds)}")
    print(f"\n  手牌({len(obs.hand)}枚): {format_hand(obs.hand, obs.drawn_tile)}")
    print(f"  {'テンパイ!' if obs.is_tenpai else ''}")


def interactive_consult(model, device, ai_pid=0, top_k=5):
    print("\n" + "=" * 60)
    print("  AI 麻将决策咨询")
    print("=" * 60)

    hand_str = input("  手牌 (如 112233m445566pE): ").strip()
    dora_str = input("  ドラ表示牌 (如 1m): ").strip() or "1m"

    print("\n  按顺序输入可见事件 (空行结束)")
    print("  格式: P[d] dahai [牌] | P[d] chi M[目标] [牌] [付出1] [付出2]")
    print("        P[d] pon M[目标] [牌] [付出1] [付出2]")

    def read_events():
        evs = []
        while True:
            line = input("  > ").strip()
            if not line: break
            evs.append(line.split())
        return evs

    events_raw = read_events()

    init_13 = parse_hand(hand_str)[:13]
    if len(init_13) < 13:
        print(f"  ! 手牌不足13枚 ({len(init_13)})")
        return

    pool = ALL_TILES_MJAI.copy()
    for t in init_13:
        if t in pool: pool.remove(t)
    if dora_str in pool: pool.remove(dora_str)
    rnd.seed(0)
    opp_hands = [rnd.sample(pool, 13) for _ in range(3)]

    tehais = [None] * 4
    oi = 0
    for i in range(4):
        if i == ai_pid:
            tehais[i] = init_13
        else:
            tehais[i] = opp_hands[oi]
            oi += 1

    env = RiichiEnv(game_mode="4p-red-half", seed=0)
    env.apply_event({"type": "start_game"})
    env.apply_event({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": dora_str,
        "honba": 0, "kyoku": 1, "kyotaku": 0, "oya": 0,
        "scores": [25000] * 4, "tehais": tehais,
    })

    def apply_raw(parts):
        if len(parts) < 3: return
        actor = int(parts[0].lstrip("P"))
        kind = parts[1]
        if kind == "dahai":
            env.apply_event({"type": "dahai", "actor": actor,
                             "pai": parts[2], "tsumogiri": False})
        elif kind == "chi":
            env.apply_event({"type": "chi", "actor": actor,
                             "target": int(parts[2]), "pai": parts[3],
                             "consumed": parts[4:6]})
        elif kind == "pon":
            env.apply_event({"type": "pon", "actor": actor,
                             "target": int(parts[2]), "pai": parts[3],
                             "consumed": parts[4:6]})

    for ev in events_raw:
        apply_raw(ev)

    # Main loop: user inputs events → AI evaluates → user picks → AI acts → show result → repeat
    while True:
        probs, value, obs = run_model(model, env, ai_pid, device)
        if probs is None:
            print("  对局结束")
            break

        legal = list(obs.legal_actions())
        has_ron = 41 in [a.encode() for a in legal]

        if not legal:
            drawn = input("  摸到什么牌? (如 1m, 空=结束): ").strip()
            if not drawn:
                break
            env.apply_event({"type": "tsumo", "actor": ai_pid, "pai": drawn})
            probs, value, obs = run_model(model, env, ai_pid, device)
            if probs is None:
                break
            legal = list(obs.legal_actions())

        if not legal:
            print("  无合法动作")
            break

        print("\n" + "-" * 50)
        show_board(env, ai_pid)
        print(f"\n  AI 评估: V={value:+.4f}")

        sorted_actions = sorted(legal, key=lambda a: -probs[a.encode()])
        print(f"  推荐动作 Top{top_k}:")
        for i, a in enumerate(sorted_actions[:top_k]):
            atype = str(a.action_type).split(".")[-1]
            tile_str = tn(a.tile) if a.tile is not None else ""
            cons = ",".join(tn(t) for t in a.consume_tiles) if a.consume_tiles else ""
            desc = f"{atype} {tile_str}" if tile_str else atype
            if cons: desc += f" [{cons}]"
            print(f"    [{i}] {desc:<25} {probs[a.encode()]*100:>5.1f}%")
        if has_ron:
            print(f"\n  ⚠ 荣和: {probs[41]*100:.1f}% | 通过: {probs[43]*100:.1f}%")

        cmd = input("\n  你的选择 (数字, q退出, e输入下一事件): ").strip().lower()
        if cmd == "q":
            break
        if cmd == "e":
            print("  输入后续事件:")
            for ev in read_events():
                apply_raw(ev)
            continue

        if not cmd.isdigit():
            print("  请输入数字或 e/q")
            continue
        idx = int(cmd)
        if idx < 0 or idx >= len(sorted_actions):
            print(f"  超出范围 (0-{len(sorted_actions)-1})")
            continue

        chosen = sorted_actions[idx]
        atype = str(chosen.action_type).split(".")[-1]

        if atype == "DISCARD":
            env.apply_event({"type": "dahai", "actor": ai_pid,
                             "pai": tn(chosen.tile), "tsumogiri": False})
        elif atype == "RON":
            la, lp = None, None
            for p in range(4):
                ds = env.discards[p]
                if ds: la, lp = p, tn(ds[-1])
            if la is not None and lp is not None:
                env.apply_event({"type": "ron", "actor": ai_pid,
                                 "target": la, "pai": lp})
            print("  AI 荣和！")
            show_board(env, ai_pid)
            break
        elif atype == "TSUMO":
            env.apply_event({"type": "tsumo", "actor": ai_pid})
            print("  AI 自摸！")
            show_board(env, ai_pid)
            break
        elif atype == "PASS":
            env.apply_event({"type": "pass"})
        elif atype == "RIICHI":
            env.apply_event({"type": "riichi", "actor": ai_pid,
                             "pai": tn(chosen.tile)})
        else:
            print(f"  未支持: {atype}")
            continue

        print("\n" + "-" * 50)
        show_board(env, ai_pid)
        if env.done():
            print("  对局结束!")
            break
        print("\n  输入后续事件 (对手动作等):")
        for ev in read_events():
            apply_raw(ev)

    print("  对局结束!")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--ai", type=int, default=0, help="AI's seat 0-3")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    def _load_weights(path, device):
        raw = torch.load(path, map_location=device, weights_only=False)
        if isinstance(raw, dict) and "model" in raw:
            return raw["model"]
        return raw

    if args.model:
        path = args.model
        m = ActorCritic(input_dim=7310, num_actions=82)
        m.load_state_dict(_load_weights(path, device))
        m.to(device).eval()
        print(f"Loaded: {path}")
    else:
        paths = sorted(Path("checkpoints").glob("bc_epoch*.pt"))
        if paths:
            m = ActorCritic(input_dim=7310, num_actions=82)
            m.load_state_dict(torch.load(str(paths[-1]), map_location=device))
            m.to(device).eval()
            print(f"Loaded: {paths[-1]}")
        else:
            print("无训练模型，使用随机权重")
            m = ActorCritic(input_dim=7310, num_actions=82).to(device).eval()

    while True:
        interactive_consult(m, device, ai_pid=args.ai, top_k=args.top_k)
        if input("\n再来一次? (y/n): ").strip().lower() != "y":
            break


if __name__ == "__main__":
    main()
