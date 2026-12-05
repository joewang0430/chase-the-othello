<h1><img src="docs/chase-logo.svg" alt="" height="34" align="texttop">&nbsp;Chase</h1>

An Othello engine built from residual policy–value networks, PUCT tree search and an exact
endgame solver. The networks are trained by supervised learning on engine-labelled positions.

Play it in your browser: [chase.wangjue.me](https://chase.wangjue.me)  
Weights: [huggingface.co/unlightedjoe/chase-othello](https://huggingface.co/unlightedjoe/chase-othello)

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/edax_ladder_dark.svg">
  <img src="docs/edax_ladder.svg" alt="Score rate of Chase (gen3) against Edax 4.6 at levels 1 to 21, for search budgets from network only to 10,000 simulations per move" width="760">
</picture>

Each cell is 200 games against [Edax](https://github.com/abulmo/edax-reversi) 4.6. The games
start from the 100 XOT openings in `openings/xot100.jsonl`, and every opening is played once with
each colour. The score rate counts a win as 1 and a draw as ½.

How the matches were set up:

- **Chase:** a fixed number of simulations per move.
- **Edax:** a fixed level, one thread, opening book off, and a fresh process for every game.
- **Result:** at 16 empty squares the game is decided by exact solving.

Chase gets a fixed number of simulations and Edax a fixed search depth, so this is not an
equal-time comparison. At equal time, Edax is much stronger.

<details>
<summary>Table with wins–draws–losses</summary>

| Chase | Edax L1 | L5 | L10 | L15 | L21 |
|---|---|---|---|---|---|
| network only | 95.8% (190-3-7) | 31.2% (60-5-135) | 5.2% (9-3-188) | 1.2% (1-3-196) | 0.0% (0-0-200) |
| 100 simulations | 99.5% (199-0-1) | 79.5% (154-10-36) | 31.5% (54-18-128) | 15.2% (22-17-161) | 3.2% (4-5-191) |
| 400 | 100.0% (200-0-0) | 95.5% (189-4-7) | 58.5% (107-20-73) | 25.8% (42-19-139) | 14.5% (20-18-162) |
| 1,000 | 99.8% (199-1-0) | 97.8% (195-1-4) | 71.0% (128-28-44) | 35.5% (56-30-114) | 24.0% (33-30-137) |
| 2,500 | 100.0% (200-0-0) | 99.2% (197-3-0) | 81.0% (150-24-26) | 48.2% (83-27-90) | 30.5% (44-34-122) |
| 10,000 | — | — | 88.8% (166-23-11) | 64.2% (113-31-56) | 42.2% (63-43-94) |

</details>

On the [Botzone](https://en.botzone.org.cn/game/ranklist/53e1db360003e29c2ba227b8?page=0) Reversi ladder run by Peking University, Chase ranked 3rd of 744 bots as of December 5, 2026.

## How it works

**Networks.** The game is split by disc count, and each stage has its own network: a residual
network with 8 blocks, a 64-way policy head and a tanh value head. The input is four 8×8 planes:
the side to move's discs, the opponent's discs, the empty squares and the legal moves.

| Stage | Discs | Channels | Parameters |
|---|---|---|---|
| early | 12–25 | 128 | 2.62M |
| mid | 26–39 | 128 | 2.62M |
| late | 40–53 | 96 | 1.58M |

**Search.** PUCT with c_puct = 2.0. Unvisited moves start at Q = 0, and the move played is the
most-visited child of the root. Priors are the policy softmax over legal moves, with 3% spread
evenly across them. Leaves with 10 or fewer empty squares take the solver's exact result in
place of the network's value. Network evaluations are cached by position within a search.

**Symmetry.** The starting position has four symmetries: the identity, the two diagonal
reflections and the 180° rotation. A 90° rotation is not among them, because it changes the
starting position. Training data is augmented under these four.

**Training.** The networks were trained on about 39 million positions taken from generated
games, human tournament games (WTHOR) and other engines' games. Every position was labelled
with Edax at level 21, giving a best move and a win/draw/loss result. The loss is cross-entropy
on the policy, masked to legal moves, plus mean squared error on the value. The model card on
Hugging Face has the details.

## Quick start

```bash
git clone https://github.com/joewang0430/chase-the-othello
cd chase-the-othello
pip install -r requirements.txt
```

```python
import sys; sys.path.insert(0, "src")
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from net import Net
from search import Searcher
from solver import solve_sign

nets = {}
for stage, channels in [("early", 128), ("mid", 128), ("late", 96)]:
    net = Net(channels=channels).eval()
    net.load_state_dict(load_file(hf_hub_download("unlightedjoe/chase-othello", f"{stage}.safetensors")))
    nets[stage] = net

engine = Searcher(nets, solve=solve_sign)   # c_puct = 2.0, as in the evaluation

# Black to move after f5 f4 c3 f6 g5 c6 d3 d6; bit i is square i, a1 = 0, h8 = 63.
black, white = 0x60180C0000, 0x2C1820000000
move = engine.search(black, white, sims=1000)
print("abcdefgh"[move % 8] + str(move // 8 + 1))   # e3
```

## Reproducing the results

Install [Edax](https://github.com/abulmo/edax-reversi) 4.6 and a C compiler; the solver in
`eval/endgame.c` is built automatically on first use. Each cell of the table is one command:

```bash
python eval/match.py --edax /path/to/edax --level 10 --sims 400 --out results/n400_L10.jsonl
```

`--sims 0` plays the network alone. Each game starts fresh players, so a run can be stopped and
rerun with the same command; finished games in `--out` are skipped.

## Repository

| Path | Contents |
|---|---|
| `src/search.py` | Move generation and the PUCT search used for the results above |
| `src/net.py` | Network definition |
| `src/solver.py` | Exact endgame solver (negamax, alpha-beta, PVS); a readable reference, fast for the last few empty squares |
| `src/bitops.py` | Vectorised bitboard operations and the symmetry group, with a self-test |
| `eval/match.py` | Plays Chase against Edax and reports the score with a Wilson interval |
| `eval/edax.py` | Edax driver over its text protocol |
| `eval/endgame.c`, `eval/endgame.py` | Compiled exact solver used as the referee and for leaf values in matches |
| `openings/xot100.jsonl` | The 100 evaluation openings |
| `docs/` | Result figures |

## License

Apache-2.0
