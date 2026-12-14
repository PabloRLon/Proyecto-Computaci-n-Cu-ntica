import json, sys, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})
R = lambda n: json.load(open(f'results/{n}.json'))

if os.path.exists('results/e1.json'):
    e = R('e1'); c = e['cycles']
    x = np.array(e['xqp'])  # cada 5 us
    fig, ax = plt.subplots(figsize=(5, 3.2))
    t = np.arange(1, 1501, 5)[:len(x)]
    for q in range(17): ax.plot(t[:90], x[:90, q] * 1e5, lw=0.8, color='C3' if q == 8 else '0.5')
    ax.set_xlabel('t (µs)'); ax.set_ylabel(r'$x_{qp}$ (×$10^{-5}$)'); ax.set_title('Modelo de $x_{qp}(t)$ (17 qubits; D8 en rojo)')
    fig.tight_layout(); fig.savefig('figures/fig1_xqp.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.semilogx(c, e['base_raw'], '--', color='C0', label='sin muón, sin corregir')
    ax.semilogx(c, e['base_corr'], color='C0', label='sin muón, corregida')
    ax.semilogx(c, e['muon_raw'], '--', color='C3', label='con muón, sin corregir')
    ax.semilogx(c, e['muon_corr'], color='C3', label='con muón, corregida')
    ax.set_xlabel('ciclos'); ax.set_ylabel(r'$p_L$'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig('figures/fig2_pL_muon.png'); plt.close(fig)
if os.path.exists('results/e2.json'):
    e = R('e2'); c = e['cycles']
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(c, e['base'], 'k', label='sin muón')
    for k in [k for k in e if k not in ('cycles', 'base')]:
        ax.plot(c, e[k], label=('sin Cu' if k == '0' else f'{k} µm Cu'), lw=1)
    ax.set_xlabel('ciclos'); ax.set_ylabel(r'$p_L$ (corregida)'); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig('figures/fig3_cu.png'); plt.close(fig)
if os.path.exists('results/e3.json'):
    e = R('e3'); fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for p in e['pitch']:
        m = [np.mean(e['zeta'][f'{p}_{t}']) for t in e['thickness'] if f'{p}_{t}' in e['zeta']]
        s = [np.std(e['zeta'][f'{p}_{t}']) for t in e['thickness'] if f'{p}_{t}' in e['zeta']]
        ax.errorbar(e['thickness'][:len(m)], m, yerr=s, marker='o', capsize=3, label=f'separación {p} mm')
    ax.set_xlabel('espesor de Cu (µm)'); ax.set_ylabel(r'$\zeta_c$'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig('figures/fig4_zeta.png'); plt.close(fig)
if os.path.exists('results/e4.json'):
    e = R('e4'); pp = np.array([d['p_phys_cycle'] for d in e]); el = np.array([max(d['eps_corr'], 1e-9) for d in e])
    er = np.array([d['eps_raw'] for d in e])
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.loglog(pp, el, 'o-', label='con corrección (d=3)'); ax.loglog(pp, er, 's--', label='sin corregir')
    ax.loglog(pp, pp, 'k:', label='qubit físico'); ax.set_xlabel('error físico por ciclo'); ax.set_ylabel('error lógico por ciclo')
    ax.legend(fontsize=8); ax.grid(alpha=.3, which='both'); fig.tight_layout(); fig.savefig('figures/fig5_umbral.png'); plt.close(fig)
