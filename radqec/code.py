"""Surface code rotado [[9,1,3]] con 17 qubits y simulador de Pauli frame (NumPy).

Qubits: 0-8 datos, 9-12 ancillas Z (Z0..Z3), 13-16 ancillas X (X0..X3).
Matrices de chequeo: Apéndice C del paper (H_Z, H_X).
"""
import numpy as np

HZ = np.array([[1,0,0,1,0,0,0,0,0],
               [0,1,1,0,1,1,0,0,0],
               [0,0,0,1,1,0,1,1,0],
               [0,0,0,0,0,1,0,0,1]], dtype=np.uint8)
HX = np.array([[0,1,1,0,0,0,0,0,0],
               [1,1,0,1,1,0,0,0,0],
               [0,0,0,0,1,1,0,1,1],
               [0,0,0,0,0,0,1,1,0]], dtype=np.uint8)
NQ = 17
DATA = list(range(9))
ZANC = [9, 10, 11, 12]
XANC = [13, 14, 15, 16]
COORD = {i: (i % 3, i // 3) for i in DATA}   # D0 abajo-izquierda, D8 arriba-derecha
LOGICAL_Z = [0, 1, 2]                          # Z0 Z1 Z2 (equivalente a la paridad de datos)

# plaquetas (esquina inferior izquierda) -> ancilla; paridad (px+py) par => X
_PLAQ = {13: (1, -1), 14: (0, 0), 15: (1, 1), 16: (0, 2),
         9: (-1, 0), 10: (1, 0), 11: (0, 1), 12: (2, 1)}
# capa de CX según la esquina (BL, BR, TL, TR) de la plaqueta
_LAYER_X = {'TL': 0, 'TR': 1, 'BL': 2, 'BR': 3}
_LAYER_Z = {'TL': 0, 'BL': 1, 'TR': 2, 'BR': 3}


def cx_layers():
    layers = [[] for _ in range(4)]
    for anc, (px, py) in _PLAQ.items():
        corners = {'BL': (px, py), 'BR': (px + 1, py), 'TL': (px, py + 1), 'TR': (px + 1, py + 1)}
        table = _LAYER_X if anc in XANC else _LAYER_Z
        for name, (cx, cy) in corners.items():
            if 0 <= cx < 3 and 0 <= cy < 3:
                d = cy * 3 + cx
                pair = (anc, d) if anc in XANC else (d, anc)   # (control, target)
                layers[table[name]].append(pair)
    return layers


def round_ops():
    """Lista de operaciones de un ciclo de estabilizadores."""
    ops = [('R', ZANC + XANC), ('H', XANC)]
    for layer in cx_layers():
        ops.append(('CX', layer))
    ops += [('H', XANC), ('M', ZANC + XANC)]
    return ops


def _channel_sample(rng, shots, px, py, pz):
    """Muestrea Paulis (X,Z bits) para vectores de prob. por qubit (len n)."""
    u = rng.random((shots, len(px)))
    xb = (u < (px + py)[None, :])
    zb = ((u >= px[None, :]) & (u < (px + py + pz)[None, :]))
    return xb, zb


def run_round(X, Z, probs, rng, ops=None, fault=None):
    """Aplica un ciclo sobre los frames X,Z (shots, 17), in-place.

    probs: dict con arrays de tamaño 17: 'px','py','pz' (por puerta de 1/2 qubits:
    se escalan con tiempos de puerta ya incluidos en 'H','CX','RO') .
    probs = {'H':(px,py,pz), 'CX':(px,py,pz), 'RO':pflip}  (cada uno array len 17)
    Devuelve las medidas de ancillas Z (shots,4) como flips respecto de la referencia.
    fault=(idx_op, qubit, 'X'|'Y'|'Z') inyecta un Pauli determinista tras la op idx_op (tests).
    """
    ops = ops or round_ops()
    shots = X.shape[0]
    meas = None
    for k, (name, arg) in enumerate(ops):
        if name == 'R':
            X[:, arg] = False; Z[:, arg] = False
        elif name == 'H':
            X[:, arg], Z[:, arg] = Z[:, arg].copy(), X[:, arg].copy()
            if probs is not None:
                qs = np.array(arg)
                px, py, pz = (a[qs] for a in probs['H'])
                xb, zb = _channel_sample(rng, shots, px, py, pz)
                X[:, qs] ^= xb; Z[:, qs] ^= zb
        elif name == 'CX':
            c = np.array([p[0] for p in arg]); t = np.array([p[1] for p in arg])
            X[:, t] ^= X[:, c]
            Z[:, c] ^= Z[:, t]
            if probs is not None:
                qs = np.concatenate([c, t])
                px, py, pz = (a[qs] for a in probs['CX'])
                xb, zb = _channel_sample(rng, shots, px, py, pz)
                X[:, qs] ^= xb; Z[:, qs] ^= zb
        elif name == 'M':
            qs = np.array(arg)
            if probs is not None:
                pf = probs['RO'][qs]
                X[:, qs] ^= (rng.random((shots, len(qs))) < pf[None, :])
            meas = X[:, ZANC].copy()
        if fault is not None and fault[0] == k:
            _, q, p = fault
            if p in 'XY': X[:, q] ^= True
            if p in 'ZY': Z[:, q] ^= True
    return meas


def probs_from_T(t1_us, t2_us, t_cx=40.0, t_h=30.0, t_ro=140.0):
    """Construye el dict de probabilidades por qubit a partir de T1,T2 (arrays len 17)."""
    from .physics import ptgad_probs, flip_prob
    return {'H': ptgad_probs(t_h, t1_us, t2_us),
            'CX': ptgad_probs(t_cx, t1_us, t2_us),
            'RO': flip_prob(t_ro, t1_us)}


def simulate_history(t1_rounds, t2_rounds, shots, seed):
    """Simula N ciclos con ruido evolutivo.

    t1_rounds, t2_rounds: (N,17) en us. Devuelve:
      m  (shots,N,4) bits de síndrome Z medidos (flips vs. referencia),
      ts (shots,N,4) síndrome Z verdadero de los datos al final de cada ciclo,
      raw(shots,N) paridad de X-flips en Z0Z1Z2 (error lógico sin corregir).
    """
    N = t1_rounds.shape[0]
    rng = np.random.default_rng(seed)
    X = np.zeros((shots, NQ), bool); Z = np.zeros((shots, NQ), bool)
    ops = round_ops()
    m = np.zeros((shots, N, 4), bool); ts = np.zeros((shots, N, 4), bool)
    raw = np.zeros((shots, N), bool)
    hz = HZ.astype(bool)
    for r in range(N):
        pr = probs_from_T(t1_rounds[r], t2_rounds[r])
        m[:, r] = run_round(X, Z, pr, rng, ops)
        xd = X[:, :9]
        ts[:, r] = (xd.astype(np.uint8) @ HZ.T) % 2
        raw[:, r] = xd[:, LOGICAL_Z].sum(1) % 2 == 1
    return m, ts, raw
