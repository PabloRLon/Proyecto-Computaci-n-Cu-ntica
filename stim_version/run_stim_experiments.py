"""Experimentos con Stim + PyMatching (equivalentes a E1 y E4 de la versión NumPy).
Uso (desde la raíz del repo):  PYTHONPATH=. python stim_version/run_stim_experiments.py
Escribe results/stim_e1.json y results/stim_e4.json."""
import json, sys, time
import numpy as np
sys.path.insert(0, '.')
sys.path.insert(0, 'stim_version')
import stim_radiation as sr
from radqec import physics as P, strike as S
from radqec.code import NQ

SHOTS = 40000
CYC = [1, 2, 3, 5, 10, 20, 50, 100, 200, 300]
out1 = {"shots": SHOTS, "cycles": CYC}
N = max(CYC)
flat = (np.full((N, NQ), P.T1_BASE_US), np.full((N, NQ), P.T2_BASE_US))
x_mu, _ = S.xqp_curves((1.2, 1.2), N, t_cu_um=0.0)
x_cu, _ = S.xqp_curves((1.2, 1.2), N, t_cu_um=13.0)
cases = {"sin_muon": flat, "muon_sin_Cu": P.t1_t2(x_mu), "muon_13um_Cu": P.t1_t2(x_cu)}
t0 = time.time()
for name, (t1, t2) in cases.items():
    for dec in ("phenom", "dem"):
        rows = []
        for n in CYC:
            corr, raw = sr.logical_error_rate(t1[:n], t2[:n], SHOTS, seed=n, decoder=dec)
            rows.append((corr, raw))
        out1[f"{name}__{dec}"] = [r[0] for r in rows]
        out1[f"{name}__raw"] = [r[1] for r in rows]
    print(name, "listo", round(time.time() - t0), "s", flush=True)
json.dump(out1, open("results/stim_e1.json", "w"), indent=1)

out4 = []
for t1b, n in [(800, 100), (400, 100), (200, 100), (100, 100), (50, 100), (25, 100), (12, 100), (6, 20), (3, 20), (1.5, 6)]:
    t1 = np.full((n, NQ), float(t1b)); t2 = 2 * t1
    pcx = P.flip_prob(P.T_CX_NS, t1b); pphys = 0.5 * (1 - (1 - 2 * pcx) ** 4)
    eps = lambda p: 0.5 * (1 - (1 - 2 * min(p, 0.4999)) ** (1 / n))
    row = {"t1b": t1b, "n": n, "p_phys_cycle": pphys}
    for dec in ("phenom", "dem"):
        corr, raw = sr.logical_error_rate(t1, t2, SHOTS, seed=7, decoder=dec)
        row[f"pL_{dec}"] = corr; row["pL_raw"] = raw; row[f"eps_{dec}"] = eps(corr); row["eps_raw"] = eps(raw)
    out4.append(row); print(row, flush=True)
json.dump(out4, open("results/stim_e4.json", "w"), indent=1)
