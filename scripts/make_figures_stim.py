"""Figuras a partir de results/stim_e1.json, stim_e4.json y e1.json. Uso: PYTHONPATH=. python scripts/make_figures_stim.py"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

e = json.load(open("results/stim_e1.json")); c = e["cycles"]
n1 = json.load(open("results/e1.json")); cc = n1["cycles"]
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
a = ax[0]
a.plot(c, e["sin_muon__raw"], "--", c="gray", label="sin corregir")
a.plot(c, e["sin_muon__phenom"], "-o", ms=3, c="C0", label="corregida, PyMatching (pesos 1)")
a.plot(c, e["sin_muon__dem"], "-o", ms=3, c="C2", label="corregida, DEM")
a.plot(cc, n1["base_corr"], ":", c="C1", label="corregida, NumPy (empates al azar)")
a.plot([300], [0.49], "k*", ms=9, label="paper (leído de la Fig. 2)")
a.plot([300], [0.22], "k*", ms=9)
a.set_xscale("log"); a.set_xlabel("ciclos"); a.set_ylabel("$p_L$"); a.set_title("(a) sin muón, T1 = 100 µs", fontsize=10)
a.grid(alpha=.3); a.legend(fontsize=7, loc="upper left")
b = ax[1]
b.plot(c, e["muon_sin_Cu__phenom"], "-o", ms=3, c="C3", label="muón, sin Cu")
b.plot(c, e["muon_13um_Cu__phenom"], "-o", ms=3, c="C4", label="muón, 13 µm Cu (modelo propio)")
b.plot(c, e["sin_muon__phenom"], "-o", ms=3, c="C0", label="sin muón")
b.set_xscale("log"); b.set_xlabel("ciclos"); b.set_title("(b) con muón, decodificador PyMatching", fontsize=10)
b.grid(alpha=.3); b.legend(fontsize=7, loc="center right")
plt.tight_layout(); plt.savefig("figures/fig6_stim_pL.png", dpi=200); plt.close()

d = json.load(open("results/stim_e4.json"))
p = np.array([r["p_phys_cycle"] for r in d])
fig, a = plt.subplots(figsize=(5.2, 3.8))
a.loglog(p, [r["eps_phenom"] for r in d], "-o", c="C0", label="PyMatching (pesos 1, como el paper)")
dem = [(r["p_phys_cycle"], r["eps_dem"]) for r in d if r["eps_dem"] > 0]
a.loglog(*zip(*dem), "-o", c="C2", label="DEM (modelo de errores del circuito)")
a.loglog([p.min(), p.max()], [p.min(), p.max()], "k--", lw=1, label="$\\varepsilon$ = $p_{fís}$")
a.set_xlabel("error físico por ciclo $p_{fís}$"); a.set_ylabel("error lógico por ciclo $\\varepsilon$")
a.grid(alpha=.3, which="both"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figures/fig7_decoder_eps.png", dpi=200); plt.close()
print("ok")
