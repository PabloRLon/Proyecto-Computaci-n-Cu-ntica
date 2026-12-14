import numpy as np
from radqec import physics as P
from radqec.code import simulate_history, NQ

def test_gamma_phi_two_forms():
    """Ec. B3 en forma de x_qp coincide con la forma en T_eff (consistencia de la derivación)."""
    from scipy.special import lambertw
    for x in (1e-8, 1e-6, 1e-4, 1e-2):
        w = lambertw(4*np.pi/x**2, 0).real
        kT_over_D = 2.0 / w
        form1 = P.EC_OVER_HBAR*kT_over_D/np.pi*np.exp(-1/kT_over_D)
        assert np.isclose(form1, P.gamma_phi_qp(x), rtol=1e-6), x

def test_t1_limits():
    t1, t2 = P.t1_t2(0.0)
    assert np.isclose(t1, 100) and np.isclose(t2, 200)
    t1, _ = P.t1_t2(1e-5)
    assert 1.5 < t1 < 3.0      # x=1e-5 => T1 ~ 2.3 us

def test_ptgad_normalised():
    for t1, t2 in ((100, 200), (2, 3.9), (0.5, 1.0)):
        px, py, pz = P.ptgad_probs(40, t1, t2)
        assert px + py + pz <= 1 and pz >= 0

def test_raw_parity_product_formula():
    """Con ruido estacionario, la paridad sin corregir cumple p(n)=1/2(1-(1-2 p1)^n) (Ec. 6)."""
    N = 40; t1 = np.full((N, NQ), 5.0); t2 = np.full((N, NQ), 10.0)   # ruido alto para estadística
    m, ts, raw = simulate_history(t1, t2, 40000, seed=3)
    p = raw.mean(0); p1 = p[0]
    pred = 0.5*(1-(1-2*p1)**np.arange(1, N+1))
    assert np.max(np.abs(p-pred)) < 0.01, np.max(np.abs(p-pred))

if __name__ == "__main__":
    for f in (test_gamma_phi_two_forms, test_t1_limits, test_ptgad_normalised, test_raw_parity_product_formula):
        f(); print(f.__name__, "OK")
