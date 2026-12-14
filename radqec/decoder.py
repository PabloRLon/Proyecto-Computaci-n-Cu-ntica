"""Decodificador de mínimo peso (pesos unitarios) para el grafo espacio-temporal de H_Z.

Equivale a MWPM con pesos uniformes sobre el grafo de detectores que construye
PyMatching.from_check_matrix(H_Z, repetitions=N): aristas espaciales (una por
qubit de datos, de frontera si el qubit toca un solo chequeo) y aristas
temporales entre rondas consecutivas. Se resuelve exactamente como un T-join
de peso mínimo mediante programación dinámica sobre las rondas (estado = paridad
de las 4 aristas temporales que cruzan, 16 estados) en vez de blossom.

El efecto lógico de la corrección es la paridad de las aristas de qubits {0,1,2}.
Los empates entre clases lógicas se resuelven al azar (semilla fija).
"""
import numpy as np
from .code import HZ, LOGICAL_Z

INF = 10**6


def _edge_syndromes():
    syn = []
    for q in range(9):
        s = 0
        for a in range(4):
            if HZ[a, q]:
                s |= 1 << a
        syn.append(s)
    return syn


def slice_table():
    """W[sigma, l] = peso mínimo de un subconjunto de aristas espaciales con síndrome sigma
    y paridad lógica l."""
    syn = _edge_syndromes()
    logical = [1 if q in LOGICAL_Z else 0 for q in range(9)]
    W = np.full((16, 2), INF, dtype=np.int32)
    for mask in range(512):
        s = 0; l = 0; w = 0
        for q in range(9):
            if mask >> q & 1:
                s ^= syn[q]; l ^= logical[q]; w += 1
        W[s, l] = min(W[s, l], w)
    return W


_W = slice_table()
_S = np.arange(16)
_POP = np.array([bin(i).count('1') for i in range(16)], dtype=np.int32)


def decode_all_cycles(m, ts, seed=0, cycles=None, return_costs=False):
    """Para cada n en `cycles` devuelve la predicción lógica de la corrección.

    m: (shots,N,4) síndromes medidos; ts: síndromes verdaderos tras cada ciclo.
    Protocolo I del paper: n rondas ruidosas + una ronda final sin ruido.
    Devuelve flip (shots,len(cycles)) uint8: paridad lógica que aplica el decodificador.
    """
    shots, N, _ = m.shape
    cycles = list(range(1, N + 1)) if cycles is None else list(cycles)
    want = set(cycles)
    rng = np.random.default_rng(seed)
    w = lambda x: int(sum(1 << i for i in range(4) if x[i]))  # noqa
    pw = (1 << np.arange(4))
    mi = (m.astype(np.int64) * pw).sum(-1)            # (shots,N) como entero de 4 bits
    ti = (ts.astype(np.int64) * pw).sum(-1)
    prev = np.zeros(shots, dtype=np.int64)
    V = np.full((shots, 16, 2), INF, dtype=np.int32)
    V[:, 0, 0] = 0
    out = np.zeros((shots, len(cycles)), dtype=np.uint8)
    costs = np.zeros((shots, len(cycles), 2), dtype=np.int32)
    idx = {c: i for i, c in enumerate(cycles)}
    Wt = _W                                           # (16,2)
    for n in range(1, N + 1):
        d_n = mi[:, n - 1] ^ prev                     # detectores de la ronda n
        prev = mi[:, n - 1]
        if n in want:
            # rondas 1..n-1 ya incluidas en V (con aristas hacia la ronda n); añadimos la ronda n
            # con su detector real y luego la ronda final perfecta: se hace abajo.
            pass
        # transición: añade la rebanada n con aristas temporales de salida s'
        sig = d_n[:, None, None] ^ _S[None, :, None] ^ _S[None, None, :]       # (shots,s,s')
        Wsig = Wt[sig]                                                          # (shots,s,s',2)
        cand = V[:, :, None, :, None] + Wsig[:, :, :, None, :]                  # (shots,s,s',l0,g)
        new0 = np.minimum(cand[..., 0, 0], cand[..., 1, 1])
        new1 = np.minimum(cand[..., 0, 1], cand[..., 1, 0])
        newV = np.stack([new0.min(1), new1.min(1)], axis=-1)                    # (shots,s',2)
        newV = newV + _POP[None, :, None]                                       # peso de aristas temporales
        newV = np.minimum(newV, INF)
        if n in want:
            # ronda final perfecta: detector = síndrome verdadero ^ última medida; s'=0 (sin salida)
            # usamos V previo a la rebanada n? No: n rondas ruidosas => V_n (recién calculado,
            # con s' que sale hacia la ronda n+1 = ronda perfecta).
            d_f = ti[:, n - 1] ^ mi[:, n - 1]
            sigf = d_f[:, None] ^ _S[None, :]                                   # (shots,s)
            Wf = Wt[sigf]                                                       # (shots,s,2)
            # el peso de las aristas temporales s' ya está en newV
            c = newV[:, :, :, None] + Wf[:, :, None, :]                         # (shots,s,l0,g)
            l1 = np.minimum(c[..., 0, 1], c[..., 1, 0]).min(1)
            l0 = np.minimum(c[..., 0, 0], c[..., 1, 1]).min(1)
            pick = np.where(l0 < l1, 0, np.where(l1 < l0, 1, rng.integers(0, 2, shots)))
            out[:, idx[n]] = pick
            costs[:, idx[n], 0] = l0; costs[:, idx[n], 1] = l1
        V = newV
    return (out, costs) if return_costs else out


def logical_error(raw, flip, cycles):
    """Error lógico tras corregir: raw (shots,N) ^ flip del decodificador."""
    cyc = np.array(cycles) - 1
    return (raw[:, cyc].astype(np.uint8) ^ flip).astype(bool)
