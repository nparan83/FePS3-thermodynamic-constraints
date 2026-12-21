"""chain_test.py - kod dogrulamasi (Hakem 1, madde 4): yalniz J1par etkin -> bagimsiz periyodik zincirler (L site).
(a) S=2 Blume-Capel zinciri: transfer matrisi ile tam chi(T) (sonlu halka, L site) ; MC: fepslib3.bcx_run
(b) klasik Heisenberg zinciri, D = 0: Fisher (1964) tam chi = beta S^2/3 (1+u)/(1-u), u = coth(K) - 1/K, K = beta J S^2 (sonsuz zincir)
(c) klasik Heisenberg zinciri, D = 2.66: eksenel simetrik transfer integrali (Gauss-Legendre); MC: fepslib4.heisk_run
(b, c) MC ile karsilastirma sonlu halka (L site) tam sonucuyla; (b) icin Fisher sonsuz zincir ile de capraz kontrol.
chi birimi motorla ayni: N Var(m)/(kB T), m = site basina S_z ortalamasi (1/meV)."""
import json, sys, os, time
import numpy as np
from scipy.special import i0e
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fepslib2 import KB
from fepslib3 import bcx_run
from fepslib4 import heisk_run

def bc_exact(J, D, T, L, h=1e-4):
    v = np.array([-2., -1., 0., 1., 2.]); b = 1.0 / (KB * T)
    def lnZ(hh):
        A = np.exp(b * (J * np.outer(v, v) + 0.5 * D * (v[:, None]**2 + v[None, :]**2) + 0.5 * hh * (v[:, None] + v[None, :])))
        w = np.linalg.eigvalsh(A); m = w.max(); return L * np.log(m) + np.log(np.sum((w / m)**L))
    d2 = (lnZ(h) - 2 * lnZ(0.0) + lnZ(-h)) / h**2
    return d2 / (b * L)                                  # chi per site = (1/(beta N)) d2 lnZ/dh2

def fisher(J, T, S=2.0):
    b = 1.0 / (KB * T); K = b * J * S * S; u = 1 / np.tanh(K) - 1 / K
    return b * S * S / 3 * (1 + u) / (1 - u)

def heis_axial_exact(J, D, T, S=2.0, n=400, L=None):
    """sonsuz zincir chi_zz: eksenel simetrik cekirdek, z = cos(theta) uzerinde Gauss-Legendre."""
    b = 1.0 / (KB * T); z, w = np.polynomial.legendre.leggauss(n); s = np.sqrt(1 - z**2)
    a = b * J * S * S * s[:, None] * s[None, :]
    lnk = b * J * S * S * z[:, None] * z[None, :] + np.log(i0e(a)) + np.abs(a) + 0.5 * b * D * S * S * (z[:, None]**2 + z[None, :]**2)
    lnk -= lnk.max(); K = np.exp(lnk) * np.sqrt(w[:, None] * w[None, :])
    lam, U = np.linalg.eigh(K); o = np.argsort(lam)[::-1]; lam, U = lam[o], U[:, o]
    zz = U.T @ (z[:, None] * U)
    if L is None:
        r = lam[1:] / lam[0]; c = zz[0, 1:]**2
        return b * S * S * ((U[:, 0]**2 * z**2).sum() + 2 * np.sum(c * r / (1 - r)))
    q = lam / lam[0]; Z = np.sum(q**L)          # sonlu halka (L site), periyodik; negatif ozdegerler AFM icin gerekli
    tot = sum(np.sum(np.outer(q**(L - k), q**k) * zz**2) for k in range(L))
    return b * S * S * tot / Z

def main():
    L = int(os.environ.get('LCH', '48')); EQ, ME = 4000, 16000; out = []
    cases = [('BC', 2.0, 2.66, T) for T in (40., 70., 100., 140., 200.)] + \
            [('HD0', 1.0, 0.0, T) for T in (15., 30., 50., 80.)] + \
            [('HD', 2.0, 2.66, T) for T in (40., 70., 100., 140.)]
    if os.environ.get('AFM') == '1':
        cases = [('BC', -2.0, 2.66, T) for T in (40., 70., 100., 140., 200.)] + [('HD', -2.0, 2.66, T) for T in (40., 70., 100., 140.)]
    tag = '_afm' if os.environ.get('AFM') == '1' else ''
    for kind, J, D, T in cases:
        for seed in (1, 2):
            t0 = time.time()
            if kind == 'BC':
                r = bcx_run(L, (J, 0.0, 0.0, 0.0, 0.0), D, T, neq=EQ, nmeas=ME, seed=seed); ex = bc_exact(J, D, T, L)
            else:
                r = heisk_run(L, (J, 0.0, 0.0, 0.0, 0.0), D, T, neq=EQ, nmeas=ME, seed=seed)
                ex = heis_axial_exact(J, D, T, L=L)
            rec = dict(kind=kind, J=J, D=D, T=T, L=L, seed=seed, chi_mc=float(r['chi']), chi_exact=float(ex), sec=time.time() - t0)
            out.append(rec); print(json.dumps(rec), flush=True)
            with open('chain_test_L%d%s.jsonl' % (L, tag), 'a') as f: f.write(json.dumps(rec) + '\n')

if __name__ == '__main__':
    main()
