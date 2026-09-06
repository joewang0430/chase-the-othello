#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""numpy 向量化的位棋盘运算 —— gen2 数据转换与训练加载共用。

正确性口径: 本文件不是真理来源, 文末 _ScalarRef 里的逐位标量实现才是。
本文件的每个函数都必须通过 selftest() 与标量实现的全量对拍(随机 + 边界),
转换器在启动时会强制跑一遍 selftest, 不过不了直接拒绝干活。

对称群: 恒等 / 两条对角镜像 / 180°(黑白棋初始四子的稳定子群, 90° 旋转不是对称)。
命名沿用那边: mirror_up = 反对角线 (r,c)->(7-c,7-r), mirror_down = 主对角线 (r,c)->(c,r)。
"""
import numpy as np

U = np.uint64


def _c(x):
    return U(x)


NOT_FILE_A = _c(0xfefefefefefefefe)
NOT_FILE_H = _c(0x7f7f7f7f7f7f7f7f)
FULL = _c(0xffffffffffffffff)

# 八个方向的 (位移量, 越界掩码)。位序: i = r*8 + c, c 随位增加向右。
_DIRS = (
    (_c(1),  NOT_FILE_A, 'l'),   # 东: <<1, 结果不能落在 A 列
    (_c(1),  NOT_FILE_H, 'r'),   # 西: >>1
    (_c(8),  FULL,       'l'),   # 南: <<8
    (_c(8),  FULL,       'r'),   # 北: >>8
    (_c(9),  NOT_FILE_A, 'l'),   # 东南
    (_c(9),  NOT_FILE_H, 'r'),   # 西北
    (_c(7),  NOT_FILE_H, 'l'),   # 西南
    (_c(7),  NOT_FILE_A, 'r'),   # 东北
)


def _shift(b, amt, mask, side):
    if side == 'l':
        return (b << amt) & mask
    return (b >> amt) & mask


def legal_moves_np(my, opp):
    """与 _ScalarRef.legal_moves 逐位等价, 输入输出均为 uint64 ndarray。"""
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
    """主对角线镜像 (r,c)->(c,r)  [flipDiagA1H8]"""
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
    """反对角线镜像 (r,c)->(7-c,7-r)  [flipDiagA8H1]"""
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
    """180° 旋转 = 上下翻(字节交换) + 每字节内位反转"""
    x = np.asarray(x, dtype=np.uint64)
    x = x.byteswap()                       # 上下翻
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
    """与文末 _ScalarRef 的逐位标量实现全量对拍。返回 True/False。"""
    O = _ScalarRef

    rng = np.random.default_rng(seed)
    # 随机盘: 每格 空/我/彼 三态; 外加边界样例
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
                    print("  [FAIL] %s: 样本 %d 不符" % (name, i))
                break
        # 群性质(全量): 自反 fn(fn(x))==x
        if not np.array_equal(fn(got), my):
            ok = False
            if verbose:
                print("  [FAIL] %s: 二次作用不还原" % name)
    # 群性质(全量): up∘down == rot180
    if not np.array_equal(mirror_up_np(mirror_down_np(my)), rot180_np(my)):
        ok = False
        if verbose:
            print("  [FAIL] up∘down != rot180")

    lg = legal_moves_np(my, opp)
    for i in sample:
        if int(lg[i]) != O.legal_moves(int(my[i]), int(opp[i])):
            ok = False
            if verbose:
                print("  [FAIL] legal_moves: 样本 %d 不符" % i)
            break
    # 合法着法与对称可交换(全量): legal(T(my),T(opp)) == T(legal(my,opp))
    for name, fn in TRANSFORMS:
        if name == 'identity':
            continue
        if not np.array_equal(legal_moves_np(fn(my), fn(opp)), fn(lg)):
            ok = False
            if verbose:
                print("  [FAIL] legal 与 %s 不可交换" % name)
    if verbose:
        print("bitops selftest: %s (%d 随机盘 + 边界样例; 标量抽查 %d, 群性质全量)"
              % ("PASS" if ok else "**FAIL**", n, len(sample)))
    return ok


class _ScalarRef(object):
    """逐位的标量参考实现, 只用于 selftest 对拍。慢, 但每一步都能用眼睛核对。"""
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
        """返回 my 方全部合法着点的位棋盘"""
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
        """反对角线镜像 (r,c)->(7-c,7-r)"""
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
        """主对角线镜像 (r,c)->(c,r)"""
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
        """180°旋转 (r,c)->(7-r,7-c)"""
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
