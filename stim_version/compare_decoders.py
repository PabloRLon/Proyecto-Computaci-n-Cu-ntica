"""Comprueba, con los MISMOS datos de síndromes, el decodificador por programación dinámica (NumPy, empates al azar)
contra PyMatching (grafo fenomenológico, pesos 1). Uso: PYTHONPATH=. python stim_version/compare_decoders.py"""
import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'stim_version')
import stim_radiation as sr
from radqec import physics as P
from radqec.code import simulate_history
from radqec.decoder import decode_all_cycles, logical_error
n, S = 105, 20000
t1 = np.full((n, 17), P.T1_BASE_US); t2 = np.full((n, 17), P.T2_BASE_US)
m, ts, raw = simulate_history(t1, t2, S, seed=5)
le_dp = logical_error(raw, decode_all_cycles(m, ts, seed=6, cycles=[n]), [n])[:, 0]
mm = m[:, :n, :].astype(np.uint8)
D = np.zeros((S, n + 1, 4), dtype=np.uint8)
D[:, 0] = mm[:, 0]; D[:, 1:n] = mm[:, 1:] ^ mm[:, :-1]; D[:, n] = ts[:, n - 1].astype(np.uint8) ^ mm[:, n - 1]
pm = sr.phenom_matching(n).decode_batch(D.reshape(S, -1))[:, 0]
le_pm = (raw[:, n - 1].astype(np.uint8) ^ pm).astype(bool)
print(f"sin corregir {raw[:, n-1].mean():.3f} | DP (empates al azar) {le_dp.mean():.3f} | PyMatching {le_pm.mean():.3f}")
print(f"acuerdo por disparo: {(le_dp == le_pm).mean():.3f}  (difieren solo en disparos con empate entre clases lógicas)")
