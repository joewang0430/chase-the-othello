#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Vectorised bitboard operations (numpy, uint64).

The scalar implementation in _ScalarRef is the reference; selftest() checks
every function here against it on random and edge-case boards.

Symmetry group: identity, the two diagonal mirrors, and 180-degree rotation
(the stabiliser of the initial position; 90-degree rotations are not symmetries).
mirror_up: (r,c)->(7-c,7-r).  mirror_down: (r,c)->(c,r).
"""
import numpy as np

U = np.uint64


def _c(x):
    return U(x)


NOT_FILE_A = _c(0xfefefefefefefefe)
NOT_FILE_H = _c(0x7f7f7f7f7f7f7f7f)
FULL = _c(0xffffffffffffffff)

# (shift, wrap mask, direction) for the eight rays. Bit index i = r*8 + c.
_DIRS = (
    (_c(1),  NOT_FILE_A, 'l'),   # E
    (_c(1),  NOT_FILE_H, 'r'),   # W
    (_c(8),  FULL,       'l'),   # S
    (_c(8),  FULL,       'r'),   # N
    (_c(9),  NOT_FILE_A, 'l'),   # SE
    (_c(9),  NOT_FILE_H, 'r'),   # NW
    (_c(7),  NOT_FILE_H, 'l'),   # SW
    (_c(7),  NOT_FILE_A, 'r'),   # NE
)


def _shift(b, amt, mask, side):
    if side == 'l':
        return (b << amt) & mask
    return (b >> amt) & mask


def legal_moves_np(my, opp):
    """Legal-move bitboards for arrays of positions. Matches _ScalarRef.legal_moves."""
    my = np.asarray(my, dtype=np.uint64)
    opp = np.asarray(opp, dtype=np.uint64)
    empty = ~(my | opp)
    moves = np.zeros_like(my)
    for amt, mask, side in _DIRS:
        x = _shift(my, amt, mask, side) & opp
        for _ in range(5):
            x |= _shift(x, amt, mask, side) & opp
        moves |= _shift(x, amt, mask, side) & empty
    return moves


def mirror_down_np(x):
    """Mirror across the main diagonal, (r,c)->(c,r)."""
    x = np.asarray(x, dtype=np.uint64).copy()
    k1 = _c(0x5500550055005500)
    k2 = _c(0x3333000033330000)
    k4 = _c(0x0f0f0f0f00000000)
    t = k4 & (x ^ (x << _c(28)))
    x ^= t ^ (t >> _c(28))
    t = k2 & (x ^ (x << _c(14)))
    x ^= t ^ (t >> _c(14))
    t = k1 & (x ^ (x << _c(7)))
    x ^= t ^ (t >> _c(7))
    return x


def mirror_up_np(x):
    """Mirror across the anti-diagonal, (r,c)->(7-c,7-r)."""
    x = np.asarray(x, dtype=np.uint64).copy()
    k1 = _c(0xaa00aa00aa00aa00)
    k2 = _c(0xcccc0000cccc0000)
    k4 = _c(0xf0f0f0f00f0f0f0f)
    t = x ^ (x << _c(36))
    x ^= k4 & (t ^ (x >> _c(36)))
    t = k2 & (x ^ (x << _c(18)))
    x ^= t ^ (t >> _c(18))
    t = k1 & (x ^ (x << _c(9)))
    x ^= t ^ (t >> _c(9))
    return x


def rot180_np(x):
    """Rotate 180 degrees: byte swap, then reverse the bits within each byte."""
    x = np.asarray(x, dtype=np.uint64)
    x = x.byteswap()
    k1 = _c(0x5555555555555555)
    k2 = _c(0x3333333333333333)
    k4 = _c(0x0f0f0f0f0f0f0f0f)
    x = ((x >> _c(1)) & k1) | ((x & k1) << _c(1))
    x = ((x >> _c(2)) & k2) | ((x & k2) << _c(2))
    x = ((x >> _c(4)) & k4) | ((x & k4) << _c(4))
    return x


TRANSFORMS = (('identity', lambda a: np.asarray(a, dtype=np.uint64).copy()),
              ('up', mirror_up_np), ('down', mirror_down_np), ('rot180', rot180_np))


def selftest(n=200000, seed=20260901, verbose=True):
    """Compare every function against _ScalarRef. Returns True on success."""
    O = _ScalarRef

    rng = np.random.default_rng(seed)
    # Random boards (each square empty/mine/theirs) plus edge cases.
    r = rng.integers(0, 3, size=(n, 64), dtype=np.uint8)
    weights = np.left_shift(np.ones(64, dtype=np.uint64), np.arange(64, dtype=np.uint64))
    my = ((r == 1).astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)
    opp = ((r == 2).astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)
    edge = np.array([0, FULL, 0x8000000000000001, 0x0102040810204080,
                     0x8040201008040201, 0xff, 0xff00000000000000,
                     0x0101010101010101, 0x8080808080808080], dtype=np.uint64)
    my = np.concatenate([my, edge, np.zeros_like(edge)])
    opp = np.concatenate([opp, np.zeros_like(edge), edge])

    ok = True
    scalar = {'up': O._mirror_up, 'down': O._mirror_down, 'rot180': O._rot180}
    sample = rng.choice(len(my), size=min(3000, len(my)), replace=False)
    for name, fn in TRANSFORMS:
        if name == 'identity':
            continue
        got = fn(my)
        for i in sample:
            want = scalar[name](int(my[i]))
            if int(got[i]) != want:
                ok = False
                if verbose:
                    print("  [FAIL] %s: sample %d differs" % (name, i))
                break
        # Involution: fn(fn(x)) == x.
        if not np.array_equal(fn(got), my):
            ok = False
            if verbose:
                print("  [FAIL] %s: not an involution" % name)
    # up . down == rot180.
    if not np.array_equal(mirror_up_np(mirror_down_np(my)), rot180_np(my)):
        ok = False
        if verbose:
            print("  [FAIL] up∘down != rot180")

    lg = legal_moves_np(my, opp)
    for i in sample:
        if int(lg[i]) != O.legal_moves(int(my[i]), int(opp[i])):
            ok = False
            if verbose:
                print("  [FAIL] legal_moves: sample %d differs" % i)
            break
    # Legal moves commute with the symmetries: legal(T(my),T(opp)) == T(legal(my,opp)).
    for name, fn in TRANSFORMS:
        if name == 'identity':
            continue
        if not np.array_equal(legal_moves_np(fn(my), fn(opp)), fn(lg)):
            ok = False
            if verbose:
                print("  [FAIL] legal_moves does not commute with %s" % name)
    if verbose:
        print("bitops selftest: %s (%d random boards + edge cases; %d scalar checks)"
              % ("PASS" if ok else "FAIL", n, len(sample)))
    return ok


class _ScalarRef(object):
    """Bit-by-bit scalar reference used only by selftest."""
    FULL_MASK = 0xffffffffffffffff
    NOT_FILE_A = 0xfefefefefefefefe
    NOT_FILE_H = 0x7f7f7f7f7f7f7f7f

    @staticmethod
    def _sh_e(b):  return (b & _ScalarRef.NOT_FILE_H) << 1 & _ScalarRef.FULL_MASK
    @staticmethod
    def _sh_w(b):  return (b & _ScalarRef.NOT_FILE_A) >> 1
    @staticmethod
    def _sh_n(b):  return b >> 8
    @staticmethod
    def _sh_s(b):  return (b << 8) & _ScalarRef.FULL_MASK
    @staticmethod
    def _sh_ne(b): return (b & _ScalarRef.NOT_FILE_H) >> 7
    @staticmethod
    def _sh_nw(b): return (b & _ScalarRef.NOT_FILE_A) >> 9
    @staticmethod
    def _sh_se(b): return ((b & _ScalarRef.NOT_FILE_H) << 9) & _ScalarRef.FULL_MASK
    @staticmethod
    def _sh_sw(b): return ((b & _ScalarRef.NOT_FILE_A) << 7) & _ScalarRef.FULL_MASK

    @staticmethod
    def legal_moves(my, opp):
        """Bitboard of legal moves for the side to move."""
        R = _ScalarRef
        empty = ~(my | opp) & R.FULL_MASK
        if empty == 0:
            return 0
        moves = 0
        for sh in (R._sh_e, R._sh_w, R._sh_n, R._sh_s, R._sh_ne, R._sh_nw, R._sh_se, R._sh_sw):
            x = sh(my) & opp
            acc = 0
            while x:
                nxt = sh(x)
                acc |= nxt
                x = nxt & opp
            moves |= acc & empty
        return moves

    @staticmethod
    def _mirror_up(bb):
        """(r,c)->(7-c,7-r)"""
        res = 0
        while bb:
            lsb = bb & -bb
            i = lsb.bit_length() - 1
            r, c = divmod(i, 8)
            res |= 1 << ((7 - c) * 8 + (7 - r))
            bb ^= lsb
        return res

    @staticmethod
    def _mirror_down(bb):
        """(r,c)->(c,r)"""
        res = 0
        while bb:
            lsb = bb & -bb
            i = lsb.bit_length() - 1
            r, c = divmod(i, 8)
            res |= 1 << (c * 8 + r)
            bb ^= lsb
        return res

    @staticmethod
    def _rot180(bb):
        """(r,c)->(7-r,7-c)"""
        res = 0
        while bb:
            lsb = bb & -bb
            i = lsb.bit_length() - 1
            res |= 1 << (63 - i)
            bb ^= lsb
        return res


if __name__ == '__main__':
    import sys
    sys.exit(0 if selftest() else 1)
