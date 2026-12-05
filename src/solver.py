"""Exact endgame solver: negamax with alpha-beta and principal variation search.

Returns the final disc difference from the side to move, searched to the end of
the game with no evaluation heuristic, so the value is exact.

This is a readable reference implementation. It is fast enough for
the last handful of empty squares; deeper positions want a compiled solver.
Inside Searcher it runs at every new leaf near the end of the game, where pure
Python slows long searches down badly. For real play, pass the compiled solver
in eval/endgame.py instead: it returns the same values, much faster.
"""
from search import FULL, apply_move, legal_moves, popcount

_INF = 1 << 30


def _order(my, opp, moves_bb):
    """Legal moves, best-looking first: corners, then edges, then by flip count."""
    scored = []
    m = moves_bb
    while m:
        lsb = m & -m
        pos = lsb.bit_length() - 1
        m ^= lsb
        if pos in (0, 7, 56, 63):
            s = 1000
        elif pos < 8 or pos >= 56 or pos % 8 == 0 or pos % 8 == 7:
            s = 100
        else:
            nm, _ = apply_move(my, opp, pos)
            s = (popcount(nm) - popcount(my) - 1) * 10
        scored.append((s, pos))
    scored.sort(key=lambda t: -t[0])
    return [pos for _, pos in scored]


def _pvs(my, opp, alpha, beta, is_pv):
    moves = legal_moves(my, opp)
    if not moves:
        if not legal_moves(opp, my):
            return popcount(my) - popcount(opp)
        return -_pvs(opp, my, -beta, -alpha, is_pv)

    best = -_INF
    first = True
    for pos in _order(my, opp, moves):
        nm, no = apply_move(my, opp, pos)
        if first:
            val = -_pvs(no, nm, -beta, -alpha, True)
            first = False
        else:
            val = -_pvs(no, nm, -alpha - 1, -alpha, False)
            if alpha < val < beta and is_pv:
                val = -_pvs(no, nm, -beta, -alpha, True)
        if val > best:
            best = val
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break
    return best


def solve(my, opp):
    """Exact final disc difference for the side to move, and its best move.

    Returns (score, move); move is -1 when the side to move must pass.
    """
    moves = legal_moves(my, opp)
    if not moves:
        if not legal_moves(opp, my):
            return popcount(my) - popcount(opp), -1
        return -_pvs(opp, my, -_INF, _INF, True), -1

    alpha = -_INF
    best_score = -_INF
    best_pos = -1
    for pos in _order(my, opp, moves):
        nm, no = apply_move(my, opp, pos)
        score = -_pvs(no, nm, -_INF, -alpha, True)
        if score > best_score:
            best_score = score
            best_pos = pos
        if score > alpha:
            alpha = score
    return best_score, best_pos


def solve_sign(my, opp):
    """+1 win, 0 draw, -1 loss for the side to move. Matches Searcher's `solve`."""
    score, _ = solve(my, opp)
    return 1.0 if score > 0 else (-1.0 if score < 0 else 0.0)
