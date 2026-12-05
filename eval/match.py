#!/usr/bin/env python3
"""Chase against Edax at a fixed level, from fixed openings, both colours.

Chase searches a fixed number of simulations per move (0 = the network alone, taking
the policy's top legal move). At 16 empty squares the game is stopped and decided by
exact solving. Every game builds fresh players, so a game's result depends only on
(setting, level, opening, colour): runs can be split, parallelised or resumed.

  python eval/match.py --edax ~/edax/bin/edax --level 10 --sims 400 --out results/n400_L10.jsonl

Rerunning the same command skips games already in --out.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "eval"))

REFEREE_EMPTIES = 16
BLACK0, WHITE0 = (1 << 28) | (1 << 35), (1 << 27) | (1 << 36)   # e4 d5 / d4 e5
STAGES = (("early", 128), ("mid", 128), ("late", 96))

_W = {}


def load_nets(weights):
    import torch
    from safetensors.torch import load_file
    from net import Net
    nets = {}
    for stage, channels in STAGES:
        if weights:
            path = os.path.join(weights, stage + ".safetensors")
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("unlightedjoe/chase-othello", stage + ".safetensors")
        net = Net(channels=channels).eval()
        net.load_state_dict(load_file(path))
        nets[stage] = net
    return nets


def _init(args):
    import torch
    torch.set_num_threads(1)
    _W["args"] = args
    _W["nets"] = load_nets(args.weights)


def network_move(nets, my, opp, legal):
    import torch
    from net import build_input_planes
    from search import popcount
    pcs = popcount(my | opp)
    net = nets["early" if pcs <= 25 else ("mid" if pcs <= 39 else "late")]
    with torch.no_grad():
        logits, _ = net(build_input_planes(my, opp, legal))
    logits = logits[0].tolist()
    return max((i for i in range(64) if legal >> i & 1), key=lambda i: (logits[i], -i))


def play_game(task):
    """One game. Returns a result row; diff is from Black's side."""
    oid, moves, chase_black = task
    from search import Searcher, apply_move, legal_moves, popcount
    import endgame
    from edax import Edax
    args, nets = _W["args"], _W["nets"]
    t0 = time.time()
    searcher = Searcher(nets, solve=endgame.solve_sign)
    edax = Edax(args.edax, args.level, args.edax_dir)
    try:
        black, white, side = BLACK0, WHITE0, 1
        for mv in moves:
            pos = (int(mv[1]) - 1) * 8 + ord(mv[0]) - ord("a")
            my, opp = (black, white) if side == 1 else (white, black)
            assert legal_moves(my, opp) >> pos & 1, mv
            my, opp = apply_move(my, opp, pos)
            black, white = (my, opp) if side == 1 else (opp, my)
            side = -side
        passes = n = 0
        while True:
            my, opp = (black, white) if side == 1 else (white, black)
            empties = 64 - popcount(black | white)
            if empties <= REFEREE_EMPTIES:
                d = endgame.solve(my, opp)[0]
                diff, end = (d if side == 1 else -d), "solver"
                break
            legal = legal_moves(my, opp)
            if legal == 0:
                passes += 1
                if passes == 2:
                    diff, end = popcount(black) - popcount(white), "double_pass"
                    break
                side = -side
                continue
            passes = 0
            if (side == 1) == chase_black:
                if args.sims:
                    pos = searcher.search(my, opp, sims=args.sims)
                else:
                    pos = network_move(nets, my, opp, legal)
            else:
                pos = edax.move(my, opp)
            if pos is None or pos < 0 or not legal >> pos & 1:
                raise RuntimeError("illegal move %r in opening %d" % (pos, oid))
            my, opp = apply_move(my, opp, pos)
            black, white = (my, opp) if side == 1 else (opp, my)
            side = -side
            n += 1
    finally:
        edax.close()
    d_chase = diff if chase_black else -diff
    return {"opening_id": oid, "chase_black": chase_black,
            "score": 1.0 if d_chase > 0 else (0.0 if d_chase < 0 else 0.5),
            "diff": diff, "moves": n, "end": end, "secs": round(time.time() - t0, 2)}


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edax", required=True, help="path to the Edax executable")
    ap.add_argument("--edax-dir", default=None, help="Edax working directory (holds data/eval.dat)")
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--sims", type=int, required=True, help="simulations per move; 0 = network only")
    ap.add_argument("--openings", default=os.path.join(_ROOT, "openings", "xot100.jsonl"))
    ap.add_argument("--n-openings", type=int, default=100)
    ap.add_argument("--weights", default=None, help="local folder with *.safetensors (default: Hugging Face)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ops = [json.loads(l) for l in open(args.openings)][:args.n_openings]
    done = {}
    if os.path.exists(args.out):
        for line in open(args.out):
            if line.strip():
                r = json.loads(line)
                done[(r["opening_id"], r["chase_black"])] = r
    tasks = [(o["opening_id"], o["moves_played"], cb) for o in ops for cb in (True, False)
             if (o["opening_id"], cb) not in done]
    print("%d games, %d done, %d to play" % (2 * len(ops), len(done), len(tasks)), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if tasks:
        if not args.weights:
            load_nets(None)   # download once before the workers start
        with mp.get_context("spawn").Pool(args.workers, _init, (args,)) as pool, open(args.out, "a") as f:
            for r in pool.imap_unordered(play_game, tasks):
                f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())
                done[(r["opening_id"], r["chase_black"])] = r
                print("[%d/%d] opening %d, Chase %s: %s (%+d)  %.1fs" % (
                    len(done), 2 * len(ops), r["opening_id"],
                    "black" if r["chase_black"] else "white",
                    {1.0: "win", 0.5: "draw", 0.0: "loss"}[r["score"]],
                    r["diff"] if r["chase_black"] else -r["diff"], r["secs"]), flush=True)

    rows = list(done.values())
    w = sum(r["score"] == 1.0 for r in rows)
    d = sum(r["score"] == 0.5 for r in rows)
    s = (w + 0.5 * d) / len(rows)
    lo, hi = wilson(s, len(rows))
    print("Chase (%s) vs Edax L%d: %.1f%% [%.1f, %.1f]  W-D-L %d-%d-%d over %d games" % (
        "network only" if args.sims == 0 else "%d simulations" % args.sims, args.level,
        100 * s, 100 * lo, 100 * hi, w, d, len(rows) - w - d, len(rows)))


if __name__ == "__main__":
    main()
