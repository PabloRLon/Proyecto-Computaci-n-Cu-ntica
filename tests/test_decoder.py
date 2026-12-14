"""El decodificador DP coincide con una búsqueda exhaustiva del T-join de peso mínimo."""
import numpy as np
from radqec.decoder import decode_all_cycles, INF
from radqec.code import HZ, LOGICAL_Z

def brute(d1, df):
    """1 ronda ruidosa + ronda final: aristas espaciales (2 rebanadas x 9) y 4 temporales."""
    n = 22
    masks = np.arange(1 << n, dtype=np.int64)
    syn1 = np.zeros_like(masks); synf = np.zeros_like(masks); lg = np.zeros_like(masks)
    w = np.zeros_like(masks); tpar = np.zeros_like(masks)
    for q in range(9):
        s = sum(1 << a for a in range(4) if HZ[a, q])
        b1 = (masks >> q) & 1; bf = (masks >> (9 + q)) & 1
        syn1 ^= b1 * s; synf ^= bf * s
        if q in LOGICAL_Z: lg ^= b1 ^ bf
    for a in range(4):
        t = (masks >> (18 + a)) & 1
        tpar ^= t << a; w += t
    for q in range(18): w += (masks >> q) & 1
    ok = ((syn1 ^ tpar) == d1) & ((synf ^ tpar) == df)
    best = [INF, INF]
    for l in (0, 1):
        sel = ok & (lg == l)
        if sel.any(): best[l] = int(w[sel].min())
    return best

def test_matches_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(8):
        d1 = int(rng.integers(0, 16)); df = int(rng.integers(0, 16))
        m = np.array([[[(d1 >> a) & 1 for a in range(4)]]], bool)
        ts = np.array([[[((df ^ d1) >> a) & 1 for a in range(4)]]], bool)
        _, c = decode_all_cycles(m, ts, return_costs=True)
        assert list(c[0, 0]) == brute(d1, df), (d1, df, c[0, 0], brute(d1, df))
