"""Versión con Stim + PyMatching del mismo experimento (Protocolo I del paper).

ESTADO: este archivo SÍ se ejecutó (Stim 1.16, PyMatching 2.4) y se comparó con la versión NumPy.
Dos decodificadores:
  --decoder phenom : grafo fenomenológico unitario construido desde H_Z con repetición temporal
                     (como el "repetition MWPM decoder" del paper y como el decodificador de la versión NumPy).
  --decoder dem    : decodifica con el modelo de errores de detectores (DEM) del circuito completo
                     (conoce los errores de "hook" de las ancillas); es mucho mejor que el anterior.

Instalación:  pip install stim pymatching numpy scipy matplotlib
Uso:          python stim_version/stim_radiation.py --shots 20000 --cycles 1 10 50 100 300
"""
import sys, argparse
import numpy as np
sys.path.insert(0, '.')
import stim, pymatching
from radqec import physics as P
from radqec import strike as S
from radqec.code import cx_layers, ZANC, XANC, DATA, HZ, NQ


def _noise(c, qs, kind, t1, t2):
    """PAULI_CHANNEL_1 (PTGAD) sobre cada qubit de qs; kind = 'H' o 'CX'."""
    tg = P.T_H_NS if kind == 'H' else P.T_CX_NS
    for q in qs:
        px, py, pz = P.ptgad_probs(tg, t1[q], t2[q])
        c.append("PAULI_CHANNEL_1", [q], [float(px), float(py), float(pz)])


def add_round(c, t1, t2, noisy=True):
    c.append("R", ZANC + XANC)
    c.append("H", XANC)
    if noisy: _noise(c, XANC, 'H', t1, t2)
    for layer in cx_layers():
        flat = [q for pair in layer for q in pair]
        c.append("CX", flat)
        if noisy: _noise(c, flat, 'CX', t1, t2)
    c.append("H", XANC)
    if noisy: _noise(c, XANC, 'H', t1, t2)
    if noisy:
        for q in ZANC + XANC:
            c.append("X_ERROR", [q], float(P.flip_prob(P.T_RO_NS, t1[q])))
    c.append("M", ZANC + XANC)


def build_circuit(t1_rounds, t2_rounds):
    """n rondas ruidosas + 1 ronda sin ruido + lectura de datos en base Z."""
    c = stim.Circuit()
    c.append("R", list(range(NQ)))
    n = len(t1_rounds)
    for r in range(n + 1):
        add_round(c, t1_rounds[r] if r < n else None, t2_rounds[r] if r < n else None, noisy=(r < n))
        for j in range(4):
            if r == 0:
                c.append("DETECTOR", [stim.target_rec(-8 + j)])
            else:
                c.append("DETECTOR", [stim.target_rec(-8 + j), stim.target_rec(-16 + j)])
    c.append("M", DATA)
    for j in range(4):
        targets = [stim.target_rec(-9 - 8 + j)] + [stim.target_rec(-9 + q) for q in range(9) if HZ[j, q]]
        c.append("DETECTOR", targets)
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-9), stim.target_rec(-8), stim.target_rec(-7)], 0)
    return c


def phenom_matching(n):
    """Grafo fenomenológico: capas 0..n+1 (n rondas ruidosas, 1 sin ruido, 1 de datos), pesos 1.
    Aristas espaciales (error X en un qubit de datos) en las capas 0..n-1; temporales (error de
    medición) entre capas j y j+1 para j=0..n-1. Observable: paridad de X en los datos 0,1,2."""
    m = pymatching.Matching()
    for j in range(n):
        for q in range(9):
            checks = [k for k in range(4) if HZ[k, q]]
            fid = {0} if q in (0, 1, 2) else set()
            if len(checks) == 2:
                m.add_edge(j * 4 + checks[0], j * 4 + checks[1], fault_ids=fid, weight=1.0, merge_strategy="smallest-weight")
            else:
                m.add_boundary_edge(j * 4 + checks[0], fault_ids=fid, weight=1.0, merge_strategy="smallest-weight")
        for k in range(4):
            m.add_edge(j * 4 + k, (j + 1) * 4 + k, weight=1.0, merge_strategy="smallest-weight")
    return m


def logical_error_rate(t1_rounds, t2_rounds, shots, seed=0, decoder="dem"):
    c = build_circuit(t1_rounds, t2_rounds)
    sampler = c.compile_detector_sampler(seed=seed)
    det, obs = sampler.sample(shots, separate_observables=True)
    if decoder == "dem":
        dem = c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        pred = pymatching.Matching.from_detector_error_model(dem).decode_batch(det)
    else:
        n = len(t1_rounds)
        pred = phenom_matching(n).decode_batch(det[:, : (n + 1) * 4])   # la capa final (datos) nunca dispara
    return float(np.mean(np.any(pred != obs, axis=1))), float(np.mean(obs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--cycles", type=int, nargs="+", default=[1, 10, 50, 100, 300])
    ap.add_argument("--decoder", choices=["dem", "phenom"], default="dem")
    ap.add_argument("--cu", type=float, default=None, help="espesor de Cu (um); omitir = sin muón")
    a = ap.parse_args()
    N = max(a.cycles)
    if a.cu is None:
        t1 = np.full((N, NQ), P.T1_BASE_US); t2 = np.full((N, NQ), P.T2_BASE_US)
    else:
        x, _ = S.xqp_curves((1.2, 1.2), N, t_cu_um=a.cu); t1, t2 = P.t1_t2(x)
    print("ciclos  pL_corregida  pL_sin_corregir")
    for n in a.cycles:      # Protocolo I: una simulación completa por cada n
        corr, raw = logical_error_rate(t1[:n], t2[:n], a.shots, seed=n, decoder=a.decoder)
        print(f"{n:6d}  {corr:.4f}        {raw:.4f}")
