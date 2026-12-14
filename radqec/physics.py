"""Modelo físico (Baity et al., arXiv:2602.06202, Secs. II-III y Apéndices A-B).

Unidades: tiempos en microsegundos (us) en la API pública; las tasas internas
se calculan en s^-1 y se convierten.
"""
import numpy as np
from scipy.special import lambertw

HBAR = 1.054571817e-34      # J s
EV = 1.602176634e-19        # J

# Tabla I del paper
OMEGA01 = 2 * np.pi * 5.000e9          # rad/s
EC_OVER_HBAR = 2 * np.pi * 0.400e9     # rad/s  (EC/h = 0.4 GHz)
T1_BASE_US = 100.0
T2_BASE_US = 200.0
T_CX_NS, T_H_NS, T_RO_NS = 40.0, 30.0, 140.0

# Apéndice A
DELTA_AL = 191e-6 * EV / HBAR          # rad/s  (Delta_Al / hbar, Delta = 191 ueV)
S_DECAY = 0.05                         # us^-1
R_RECOMB = 25e-6                       # um^3 us^-1 (el paper escribe us^-2; ver informe)
N_CP = 4.38e6                          # um^-3 (densidad de pares de Cooper)


def gamma1_qp(x):
    """Delta Gamma_1(x_qp) = x/pi * sqrt(2 w01 Delta / hbar)   [s^-1]  (Ec. 1 / B2)."""
    x = np.asarray(x, dtype=float)
    return x / np.pi * np.sqrt(2 * OMEGA01 * DELTA_AL)


def gamma_phi_qp(x):
    """Delta Gamma_phi(x_qp) = EC x^2/(2 pi^2 hbar) exp(W0(4pi/x^2)/2)  [s^-1]  (Ec. 2 / B3)."""
    x = np.asarray(x, dtype=float)
    x = np.maximum(x, 1e-30)
    w = lambertw(4 * np.pi / x**2, 0).real
    return EC_OVER_HBAR * x**2 / (2 * np.pi**2) * np.exp(0.5 * w)


def t1_t2(x, t1b_us=T1_BASE_US, t2b_us=T2_BASE_US):
    """T1(x), T2(x) en us. 1/T2 = 1/(2 T1) + dGphi + Gphi_b, con Gphi_b = 1/T2b - 1/(2 T1b)."""
    g1 = 1.0 / t1b_us + gamma1_qp(x) * 1e-6          # us^-1
    gphi_b = 1.0 / t2b_us - 0.5 / t1b_us              # us^-1 (=0 si T2b = 2 T1b)
    g2 = 0.5 * g1 + gphi_b + gamma_phi_qp(x) * 1e-6
    return 1.0 / g1, 1.0 / g2


def ptgad_probs(tg_ns, t1_us, t2_us):
    """Coeficientes de Pauli del canal PTGAD (Ecs. 3-5). Devuelve (PX, PY, PZ)."""
    tg = tg_ns * 1e-3
    a = 1 - np.exp(-tg / t1_us)
    px = py = a / 4
    pz = 0.5 * (1 - np.exp(-tg / t2_us)) - a / 4
    return px, py, np.maximum(pz, 0.0)


def flip_prob(tg_ns, t1_us):
    """P(X o Y) = (1-e^{-tg/T1})/2 : prob. de bitflip por puerta."""
    return 0.5 * (1 - np.exp(-tg_ns * 1e-3 / t1_us))


def evolve_xqp(gen, t_grid_us, dt=0.1, x0=0.0):
    """Integra dx/dt = -(r n_cp) x^2 - s x + g(t) con RK4 (x normalizada, 1/us).

    gen(t) -> array (n_qubits,) con la generación normalizada g_qp/n_cp [us^-1].
    Devuelve x(t_grid) con forma (len(t_grid), n_qubits).
    """
    rn = R_RECOMB * N_CP

    def f(t, x):
        return -rn * x**2 - S_DECAY * x + gen(t)

    t_grid = np.asarray(t_grid_us, float)
    x = np.full_like(gen(0.0), x0, dtype=float)
    out = np.empty((len(t_grid), x.size))
    t = 0.0
    for i, tg in enumerate(t_grid):
        while t < tg - 1e-12:
            h = min(dt, tg - t)
            k1 = f(t, x)
            k2 = f(t + h / 2, x + h / 2 * k1)
            k3 = f(t + h / 2, x + h / 2 * k2)
            k4 = f(t + h, x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += h
        out[i] = x
    return out
