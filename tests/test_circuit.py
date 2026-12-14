"""Verifica el circuito y el simulador de Pauli frame contra un statevector exacto (17 qubits)."""
import numpy as np
from radqec.code import (round_ops, run_round, NQ, ZANC, XANC, HZ, HX, cx_layers)

class SV:
    def __init__(self, seed):
        self.psi = np.zeros(2**NQ, complex); self.psi[0] = 1
        self.rng = np.random.default_rng(seed)
    def _t(self):  # tensor con un eje por qubit (qubit 0 = eje 0)
        return self.psi.reshape([2] * NQ)
    def h(self, q):
        t = self._t(); a = np.take(t, 0, q); b = np.take(t, 1, q)
        t = np.stack([(a + b), (a - b)], q) / np.sqrt(2); self.psi = t.reshape(-1)
    def x(self, q):
        self.psi = np.flip(self._t(), q).reshape(-1)
    def z(self, q):
        t = self._t().copy(); idx = [slice(None)] * NQ; idx[q] = 1; t[tuple(idx)] *= -1; self.psi = t.reshape(-1)
    def cx(self, c, t_):
        t = self._t().copy(); idx = [slice(None)] * NQ; idx[c] = 1
        sub = t[tuple(idx)]; ax = t_ if t_ < c else t_ - 1
        t[tuple(idx)] = np.flip(sub, ax); self.psi = t.reshape(-1)
    def measure_reset(self, q):
        t = self._t(); p1 = np.sum(np.abs(np.take(t, 1, q))**2); o = int(self.rng.random() < p1)
        keep = np.take(t, o, q); keep = keep / np.linalg.norm(keep)
        zeros = np.zeros_like(keep); self.psi = np.stack([keep, zeros], q).reshape(-1)  # reset a |0>
        return o

def sv_round(sv, fault=None):
    """Ciclo con el mismo orden que round_ops(); fault=(idx_op,q,P) tras esa operación."""
    out = {}
    for k, (name, arg) in enumerate(round_ops()):
        if name == 'H':
            for q in arg: sv.h(q)
        elif name == 'CX':
            for c, t in arg: sv.cx(c, t)
        elif name == 'M':
            for q in arg: out[q] = sv.measure_reset(q)
        if fault is not None and fault[0] == k:
            _, q, p = fault
            if p in 'XY': sv.x(q)
            if p in 'ZY': sv.z(q)
    return out

def test_no_conflicts_and_coverage():
    seen = set()
    for layer in cx_layers():
        qs = [q for p in layer for q in p]
        assert len(qs) == len(set(qs)), "dos CX comparten qubit en la misma capa"
        seen |= set(layer)
    assert len(seen) == HZ.sum() + HX.sum()

def test_stabilizers_repeat():
    sv = SV(0); r1 = sv_round(sv); r2 = sv_round(sv)
    assert all(r1[q] == 0 for q in ZANC) and all(r2[q] == 0 for q in ZANC)
    assert [r1[q] for q in XANC] == [r2[q] for q in XANC]      # X: aleatorio la 1ª vez, estable después

def test_x_error_syndrome():
    for d in range(9):
        sv = SV(1); sv_round(sv); sv.x(d); r = sv_round(sv)
        assert [r[q] for q in ZANC] == list(HZ[:, d]), d

def test_frame_matches_statevector():
    """Pauli aleatorio tras una op aleatoria del ciclo 1: el síndrome Z de 2 ciclos coincide."""
    rng = np.random.default_rng(7); n_ops = len(round_ops())
    for trial in range(40):
        k = int(rng.integers(0, n_ops)); q = int(rng.integers(0, NQ)); p = 'XYZ'[int(rng.integers(0, 3))]
        sv = SV(trial); a1 = sv_round(sv, (k, q, p)); a2 = sv_round(sv)
        X = np.zeros((1, NQ), bool); Z = np.zeros((1, NQ), bool)
        m1 = run_round(X, Z, None, rng, fault=(k, q, p)); m2 = run_round(X, Z, None, rng)
        assert list(m1[0].astype(int)) == [a1[z] for z in ZANC], (k, q, p)
        assert list(m2[0].astype(int)) == [a2[z] for z in ZANC], (k, q, p)

if __name__ == "__main__":
    for f in (test_no_conflicts_and_coverage, test_stabilizers_repeat, test_x_error_syndrome, test_frame_matches_statevector):
        f(); print(f.__name__, "OK")
