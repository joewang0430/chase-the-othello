"""PUCT search over Othello bitboards.

Positions are pairs of 64-bit integers (side to move, opponent), bit i = row*8 + col.
The network and the endgame solver are supplied by the caller; see Searcher.
"""
import math
import time

import torch

FULL = 0xFFFFFFFFFFFFFFFF
NOT_A = FULL ^ 0x0101010101010101
NOT_H = FULL ^ 0x8080808080808080
_POP8 = [bin(i).count("1") for i in range(256)]
_ROW = [[float((b >> k) & 1) for k in range(8)] for b in range(256)]


def popcount(x):
    c = 0
    while x:
        c += _POP8[x & 0xFF]
        x >>= 8
    return c


def _e(b):  return (b & NOT_H) << 1 & FULL
def _w(b):  return (b & NOT_A) >> 1
def _n(b):  return b >> 8
def _s(b):  return (b << 8) & FULL
def _ne(b): return (b & NOT_H) >> 7
def _nw(b): return (b & NOT_A) >> 9
def _se(b): return ((b & NOT_H) << 9) & FULL
def _sw(b): return ((b & NOT_A) << 7) & FULL


_RAYS = (_e, _w, _n, _s, _ne, _nw, _se, _sw)


def legal_moves(me, opp):
    """Bitboard of squares where `me` can play."""
    empty = ~(me | opp) & FULL
    if empty == 0:
        return 0
    moves = 0
    for sh in _RAYS:
        x = sh(me) & opp
        acc = 0
        while x:
            nxt = sh(x)
            acc |= nxt
            x = nxt & opp
        moves |= acc & empty
    return moves


def apply_move(me, opp, pos):
    """Play `pos` for `me`; returns (me, opp) after the move. pos < 0 is a pass."""
    if pos < 0:
        return opp, me
    bit = 1 << pos
    if (me | opp) & bit:
        return me, opp
    flips = 0
    for sh in _RAYS:
        cur = sh(bit)
        line = 0
        while cur & opp:
            line |= cur
            cur = sh(cur)
        if cur & me:
            flips |= line
    if flips == 0:
        return me, opp
    return me | bit | flips, opp & ~flips


def _fill_plane(vals, base, bb):
    for r in range(8):
        o = base + (r << 3)
        vals[o:o + 8] = _ROW[(bb >> (r << 3)) & 0xFF]


class Node(object):
    """One position. Edge statistics live in the parent's parallel lists."""
    __slots__ = ("my", "opp", "moves", "P", "N", "W", "children", "n_total", "terminal_v", "v")

    def __init__(self, my, opp):
        self.my = my
        self.opp = opp
        self.moves = None      # legal squares, ascending; [-1] for a pass node
        self.P = None          # priors
        self.N = None          # visit counts
        self.W = None          # summed values, side-to-move view
        self.children = None
        self.n_total = 0
        self.terminal_v = None  # exact value once known (+1/0/-1)
        self.v = None           # network value at expansion


class Searcher(object):
    """PUCT with a per-search evaluation cache.

    nets:   {"early": net, "mid": net, "late": net}; a missing stage falls back to
            its nearest neighbour. Stage by disc count: <=25, 26-39, >=40.
    solve:  optional callable (my, opp) -> +1/0/-1 exact result for the side to move,
            or None. Used once a position has at most `solver_empties` empty squares.
            solver.solve_sign works but is slow here; eval/endgame.solve_sign is the
            compiled equivalent.
    """

    def __init__(self, nets, solve=None, c_puct=2.0, prior_floor=0.03,
                 solver_empties=10, cache_max=60000):
        self.nets = nets
        self.solve = solve
        self.c_puct = c_puct
        self.prior_floor = prior_floor
        self.solver_empties = solver_empties
        self.cache_max = cache_max
        self._cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.last_root = None
        self.last_stats = None

    # -- evaluation ------------------------------------------------------------

    def _net_for(self, pcs):
        if pcs <= 25:
            order = ("early", "mid", "late")
        elif pcs <= 39:
            order = ("mid", "early", "late")
        else:
            order = ("late", "mid", "early")
        for k in order:
            net = self.nets.get(k)
            if net is not None:
                return net
        return None

    def _evaluate_raw(self, my, opp, legal, moves):
        """Network forward. Returns (priors over `moves`, value)."""
        net = self._net_for(popcount(my | opp))
        if net is None:
            u = 1.0 / len(moves)
            return [u] * len(moves), 0.0
        vals = [0.0] * 256
        _fill_plane(vals, 0, my)
        _fill_plane(vals, 64, opp)
        _fill_plane(vals, 128, (~(my | opp)) & FULL)
        _fill_plane(vals, 192, legal)
        x = torch.tensor(vals, dtype=torch.float32).view(1, 4, 8, 8)
        with torch.no_grad():
            logits, val = net(x)
        logits = logits[0].tolist()
        v = float(val[0, 0])
        ls = [logits[q] for q in moves]
        mx = max(ls)
        es = [math.exp(t - mx) for t in ls]
        ssum = sum(es)
        eps = self.prior_floor
        u = eps / len(moves)
        k = 1.0 - eps
        return [k * e / ssum + u for e in es], v

    def _evaluate(self, my, opp, legal, moves):
        """Cached forward. The prior list is shared between nodes and never mutated."""
        key = (my, opp)
        got = self._cache.get(key)
        if got is not None:
            self.cache_hits += 1
            return got
        self.cache_misses += 1
        res = self._evaluate_raw(my, opp, legal, moves)
        if len(self._cache) >= self.cache_max:
            self._cache.clear()
        self._cache[key] = res
        return res

    def _exact(self, my, opp):
        if self.solve is None or 64 - popcount(my | opp) > self.solver_empties:
            return None
        return self.solve(my, opp)

    def _leaf_value(self, my, opp):
        """Value of a position without creating a node (used for pass nodes)."""
        v = self._exact(my, opp)
        if v is not None:
            return v
        legal = legal_moves(my, opp)
        if legal == 0:
            if legal_moves(opp, my) == 0:
                d = popcount(my) - popcount(opp)
                return 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
            return -self._leaf_value(opp, my)
        moves = []
        m = legal
        while m:
            lsb = m & -m
            moves.append(lsb.bit_length() - 1)
            m ^= lsb
        _, v = self._evaluate(my, opp, legal, moves)
        return v

    # -- tree ------------------------------------------------------------------

    def _expand(self, node):
        my, opp = node.my, node.opp
        v = self._exact(my, opp)
        if v is not None:
            node.terminal_v = v
            return v
        legal = legal_moves(my, opp)
        if legal == 0:
            if legal_moves(opp, my) == 0:
                d = popcount(my) - popcount(opp)
                node.terminal_v = 1.0 if d > 0 else (-1.0 if d < 0 else 0.0)
                return node.terminal_v
            node.moves = [-1]
            node.P = [1.0]
            node.N = [0]
            node.W = [0.0]
            node.children = [None]
            return -self._leaf_value(opp, my)
        moves = []
        m = legal
        while m:
            lsb = m & -m
            moves.append(lsb.bit_length() - 1)
            m ^= lsb
        P, v = self._evaluate(my, opp, legal, moves)
        node.moves = moves
        node.P = P
        node.v = v
        node.N = [0] * len(moves)
        node.W = [0.0] * len(moves)
        node.children = [None] * len(moves)
        return v

    def _simulate(self, root):
        node = root
        path_nodes = []
        path_idx = []
        c = self.c_puct
        while True:
            if node.terminal_v is not None:
                v = node.terminal_v
                break
            N, W, P = node.N, node.W, node.P
            st = c * math.sqrt(node.n_total + 1.0)
            best = -1e30
            bi = 0
            for i in range(len(P)):
                n_i = N[i]
                if n_i:
                    sc = W[i] / n_i + st * P[i] / (1.0 + n_i)
                else:
                    sc = st * P[i]
                if sc > best:
                    best = sc
                    bi = i
            path_nodes.append(node)
            path_idx.append(bi)
            child = node.children[bi]
            if child is None:
                pos = node.moves[bi]
                if pos < 0:
                    cmy, copp = node.opp, node.my
                else:
                    nm, no = apply_move(node.my, node.opp, pos)
                    cmy, copp = no, nm
                child = Node(cmy, copp)
                node.children[bi] = child
                v = self._expand(child)
                break
            node = child
        for k in range(len(path_nodes) - 1, -1, -1):
            v = -v
            nd = path_nodes[k]
            i = path_idx[k]
            nd.N[i] += 1
            nd.W[i] += v
            nd.n_total += 1

    # -- entry -----------------------------------------------------------------

    def search(self, my, opp, sims=None, seconds=None):
        """Return the chosen square (0-63), or None if `my` has no legal move.

        Stops after `sims` simulations, or when `seconds` elapse, whichever comes first.
        Give `sims` alone for hardware-independent, reproducible results.
        """
        self.last_stats = None
        legal = legal_moves(my, opp)
        if legal == 0:
            return None
        if legal & (legal - 1) == 0:
            self.last_stats = {"sims": 0, "ms": 0.0}
            return legal.bit_length() - 1
        t0 = time.perf_counter()
        deadline = t0 + seconds if seconds is not None else float("inf")
        root = Node(my, opp)
        self._expand(root)
        self.last_root = root
        if root.moves is None:
            return None
        n = 0
        simulate = self._simulate
        clock = time.perf_counter
        if sims:
            while n < sims and clock() < deadline:
                simulate(root)
                n += 1
        else:
            while clock() < deadline:
                simulate(root)
                n += 1
        if root.n_total == 0:
            bi = max(range(len(root.P)), key=lambda i: root.P[i])
            q = 0.0
        else:
            bi = max(range(len(root.moves)),
                     key=lambda i: (root.N[i],
                                    (root.W[i] / root.N[i]) if root.N[i] else -2.0,
                                    root.P[i]))
            q = (root.W[bi] / root.N[bi]) if root.N[bi] else 0.0
        self.last_stats = {"sims": n, "ms": (clock() - t0) * 1000.0, "q": q, "n": root.N[bi]}
        return root.moves[bi]
