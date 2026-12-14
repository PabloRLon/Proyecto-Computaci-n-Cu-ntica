"""La versión Stim y la versión NumPy deben dar el mismo error sin corregir (mismo circuito y ruido)."""
import importlib.util
import numpy as np
import pytest

pytest.importorskip("stim")
pytest.importorskip("pymatching")
from radqec import physics as P
from radqec.code import simulate_history


def _load_stim_module():
    spec = importlib.util.spec_from_file_location("sr", "stim_version/stim_radiation.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_raw_error_matches_numpy():
    sr = _load_stim_module()
    n, S = 50, 20000
    t1 = np.full((n, 17), P.T1_BASE_US); t2 = np.full((n, 17), P.T2_BASE_US)
    _, _, raw = simulate_history(t1, t2, S, seed=1)
    p_np = raw[:, n - 1].mean()
    _, p_stim = sr.logical_error_rate(t1, t2, S, seed=2, decoder="phenom")
    sigma = np.sqrt(2 * p_np * (1 - p_np) / S)
    assert abs(p_np - p_stim) < 4 * sigma, (p_np, p_stim)


def test_dem_decoder_beats_phenom():
    sr = _load_stim_module()
    n = 50
    t1 = np.full((n, 17), P.T1_BASE_US); t2 = np.full((n, 17), P.T2_BASE_US)
    c_dem, _ = sr.logical_error_rate(t1, t2, 20000, seed=3, decoder="dem")
    c_ph, _ = sr.logical_error_rate(t1, t2, 20000, seed=3, decoder="phenom")
    assert c_dem < c_ph
