"""Python binding for the compiled exact solver in endgame.c.

The shared library is built next to this file on first use (needs a C compiler).
solve() and solve_sign() return the same values as solver.py, much faster.
"""
import ctypes
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "endgame.c")
_LIB = os.path.join(_HERE, "libendgame.dylib" if sys.platform == "darwin" else "libendgame.so")
_fn = None


def _load():
    global _fn
    if _fn is None:
        if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", _LIB, _SRC], check=True)
        fn = ctypes.CDLL(_LIB).solve_endgame
        fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
        fn.restype = ctypes.c_int
        _fn = fn
    return _fn


def solve(my, opp):
    """(final disc difference for the side to move, best square or -1)."""
    best = ctypes.c_int(-1)
    score = _load()(my, opp, ctypes.byref(best))
    return score, best.value


def solve_sign(my, opp):
    """+1 / 0 / -1: win, draw or loss for the side to move."""
    d = solve(my, opp)[0]
    return 1 if d > 0 else (-1 if d < 0 else 0)
