"""Modelo FENOMENOLÓGICO del impacto de un muón (sustituye a Geant4/G4CMP).

El paper obtiene g_qp(t) de Geant4+G4CMP. Esos datos no están disponibles aquí, así
que se propone una g_qp(t) paramétrica calibrada de forma cualitativa con la Fig. 1(a):
pico de x_qp ~ 3e-5 (qubits lejanos) a ~ 8e-5 (el más cercano) alrededor de 40-50 us y
cola de cientos de us. TODOS los parámetros de este archivo son supuestos propios.
"""
import numpy as np
from . import physics as P
from .code import COORD, NQ, ZANC, XANC, simulate_history
from .decoder import decode_all_cycles, logical_error

# parámetros del modelo (supuestos)
TAU_G = 30.0        # us, componente lenta de llegada de fonones (gamma retardada)
TAU_F = 2.0         # us, componente rápida (ráfaga inicial)
F_FAST = 0.10       # fracción de la inyección en la ráfaga rápida
A_FAR = 3.6e-6      # amplitud (us^-1 normalizada) para qubits lejanos
A_NEAR = 1.2e-5     # amplitud extra para el qubit más cercano
LAM = 0.6           # mm, longitud de decaimiento de la parte "directa"
V_PH = 8.0          # mm/us, velocidad de fonones (retardo d/v)
LAM_CU = 1.5        # um, espesor típico de la capa de Cu (atenuación)
FLOOR_FAR, FLOOR_NEAR = 0.01, 0.30   # fracción residual con Cu grueso (lejos / cerca)


def qubit_positions(pitch_mm=1.0):
    """Posiciones (mm) de los 17 qubits, centradas en el origen; datos con paso `pitch_mm`."""
    pos = np.zeros((NQ, 2))
    for i in range(9):
        x, y = COORD[i]; pos[i] = ((x - 1) * pitch_mm, (y - 1) * pitch_mm)
    # ancillas en el centro de su plaqueta (las de frontera se salen medio paso)
    from .code import _PLAQ
    for a, (px, py) in _PLAQ.items():
        pos[a] = ((px + 0.5 - 1) * pitch_mm, (py + 0.5 - 1) * pitch_mm)
    return pos


def cu_factor(t_cu_um, d_mm, pitch_mm=1.0):
    """Fracción de fonones energéticos que sobreviven con t_cu de Cu (supuesto fenomenológico).
    Lejos del impacto la atenuación es más fuerte (más tiempo de vuelo)."""
    near = np.exp(-d_mm / LAM)   # distancia ABSOLUTA (mm): la geometría escalada sí cambia el resultado
    floor = FLOOR_FAR + (FLOOR_NEAR - FLOOR_FAR) * near
    return floor + (1 - floor) * np.exp(-t_cu_um / LAM_CU)


def xqp_curves(strike_xy, n_cycles, t_cu_um=0.0, pitch_mm=1.0):
    """x_qp(t) de los 17 qubits en t = 1..n_cycles us (strike en mm)."""
    pos = qubit_positions(pitch_mm)
    d = np.linalg.norm(pos - np.asarray(strike_xy)[None, :], axis=1)
    amp = A_FAR + A_NEAR * np.exp(-d / LAM)
    amp = amp * cu_factor(t_cu_um, d, pitch_mm)
    delay = d / V_PH

    def gen(t):
        tt = np.maximum(t - delay, 0.0)
        slow = (tt / TAU_G**2) * np.exp(-tt / TAU_G)
        fast = (tt / TAU_F**2) * np.exp(-tt / TAU_F)
        return amp * TAU_G * ((1 - F_FAST) * slow + F_FAST * fast)   # integral total = amp*TAU_G
    t_grid = np.arange(1, n_cycles + 1, dtype=float)
    return P.evolve_xqp(gen, t_grid), d


def t_rounds_from_x(x, t1b=P.T1_BASE_US, t2b=P.T2_BASE_US):
    """(N,17) x_qp -> (N,17) T1,T2."""
    return P.t1_t2(x, t1b, t2b)


def run_pL(t1r, t2r, shots, seed, cycles):
    """p_L(n) sin corregir y corregida para los ciclos pedidos."""
    m, ts, raw = simulate_history(t1r, t2r, shots, seed)
    flip = decode_all_cycles(m, ts, seed=seed + 1, cycles=cycles)
    le = logical_error(raw, flip, cycles)
    cyc = np.array(cycles) - 1
    return raw[:, cyc].mean(0), le.mean(0)
