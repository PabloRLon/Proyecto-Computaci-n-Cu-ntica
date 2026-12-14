"""Corre los experimentos y guarda results/*.json. Uso: python scripts/run_experiments.py E1|E2|E3|E4"""
import sys, json, time, numpy as np
sys.path.insert(0, '.')
from radqec import strike as S, physics as P
from scipy.stats import qmc

SEED = 2026
STRIKE = (1.2, 1.2)           # mm, cerca de D8 (como en la Fig. 1a)
CYC = sorted(set(int(c) for c in np.unique(np.round(np.geomspace(1, 1500, 45)))))

def flat(n): return np.full((n, 17), P.T1_BASE_US), np.full((n, 17), P.T2_BASE_US)

def e1():
    """Línea base vs. muon sin mitigación (Fig. 3a, curvas 'No muon' y 'No Cu'). Tambien Fig. 2 (sin corregir/corregida)."""
    N = 1500; x, d = S.xqp_curves(STRIKE, N)
    t1, t2 = P.t1_t2(x)
    b = S.run_pL(*flat(N), 4000, SEED, CYC)
    m = S.run_pL(t1, t2, 4000, SEED + 1, CYC)
    json.dump(dict(cycles=CYC, base_raw=b[0].tolist(), base_corr=b[1].tolist(), muon_raw=m[0].tolist(),
                   muon_corr=m[1].tolist(), xqp_peak=x.max(0).tolist(), xqp=x[::5].tolist(), dist=d.tolist()),
              open('results/e1.json', 'w'))

def e2():
    """Efecto del espesor de Cu para un impacto (Fig. 3a)."""
    N = 1000; cyc = [c for c in CYC if c <= N]
    out = {'cycles': cyc}
    out['base'] = S.run_pL(*flat(N), 3000, SEED, cyc)[1].tolist()
    for tcu in [0, 0.2, 0.5, 1, 2, 3, 5, 8, 13]:
        x, _ = S.xqp_curves(STRIKE, N, t_cu_um=tcu); t1, t2 = P.t1_t2(x)
        out[str(tcu)] = S.run_pL(t1, t2, 3000, SEED + 7, cyc)[1].tolist()
        json.dump(out, open('results/e2.json', 'w'))

def e3():
    """Brecha de desempeño zeta_c vs espesor de Cu y separación de qubits (Fig. 3b), 8 impactos Sobol."""
    N = 400; cyc = list(range(5, N + 1, 5)); NS = 8
    sob = qmc.Sobol(2, scramble=True, seed=SEED).random(NS)
    out = {'cycles': cyc, 'thickness': [0, 0.5, 2, 13], 'pitch': [1, 2, 4], 'zeta': {}, 'strikes': {}}
    for pitch in out['pitch']:
        half = 5.0 * pitch
        base = S.run_pL(*flat(N), 1500, SEED, cyc)[1]
        strikes = (sob * 2 - 1) * half
        out['strikes'][str(pitch)] = strikes.tolist()
        for tcu in out['thickness']:
            z = []
            for k, sxy in enumerate(strikes):
                x, _ = S.xqp_curves(sxy, N, t_cu_um=tcu, pitch_mm=pitch); t1, t2 = P.t1_t2(x)
                pl = S.run_pL(t1, t2, 1500, SEED + 100 + k, cyc)[1]
                z.append(float(np.mean(pl - base)))
            out['zeta'][f'{pitch}_{tcu}'] = z
            json.dump(out, open('results/e3.json', 'w'))

def e4():
    """Aporte: p_L vs tasa de error físico (escala de T1 base) y seudoumbral."""
    out = []
    for t1b in [800, 400, 200, 100, 50, 25, 12, 6, 3, 1.5]:
        n = 100 if t1b >= 12 else (20 if t1b >= 3 else 6)
        t1 = np.full((n, 17), float(t1b)); t2 = 2 * t1
        shots = 20000 if t1b >= 50 else 8000
        raw, corr = S.run_pL(t1, t2, shots, SEED + int(t1b * 10), [n])
        pcx = P.flip_prob(P.T_CX_NS, t1b)
        p_phys = 0.5 * (1 - (1 - 2 * pcx) ** 4)          # un qubit de datos tras 4 CX
        eps = lambda p: 0.5 * (1 - (1 - 2 * min(max(p, 0), 0.4999)) ** (1.0 / n))
        out.append(dict(t1b=t1b, n=n, shots=shots, p_phys_cycle=float(p_phys), pL_raw=float(raw[0]), pL_corr=float(corr[0]),
                        eps_raw=float(eps(raw[0])), eps_corr=float(eps(corr[0]))))
        json.dump(out, open('results/e4.json', 'w'))

if __name__ == '__main__':
    t = time.time(); globals()[sys.argv[1].lower()](); print(sys.argv[1], 'listo en', round(time.time() - t), 's')
