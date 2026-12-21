"""Energy check of the MC engines (fepslib2/3/5) against an independent bond list built from site coordinates.
Random Blume-Capel and Heisenberg configurations, L = 12, seven published sets; DM term on first-neighbour bonds;
E_FM - E_zz per site compared with Table 4. Run from this folder: python energy_check.py > energy_check.log"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fepslib2 import coords, energy_per_site, jvec, active, zigzag_patterns, S3
from fepslib3 import nbfield
from fepslib5 import dmfield

SETS = {'Wildes4': (1.96, 1.96, -0.31, -0.90, 0.0), 'Wildes2': (1.80, 1.80, -0.094, -1.28, 0.0),
        'Lancon': (2.92, 2.92, -0.08, -1.92, 0.0), 'Yang': (3.13, 3.13, -0.34, -2.01, 0.0),
        'Amirabbasi': (1.0025, -0.815, -0.31, -1.4275, 0.375), 'Olsen': (2.10, 2.10, -0.21, -2.60, 0.0),
        'Chaturvedi': (2.60, -2.20, -1.90, -0.60, 0.0)}
TABLE4 = {'Wildes4': 7.92, 'Wildes2': 9.66, 'Lancon': 12.64, 'Yang': 17.04, 'Amirabbasi': 22.35, 'Olsen': 26.16, 'Chaturvedi': 46.40}

def pairs(L):
    I, Jj = np.indices((L, L)); I = I.ravel(); Jj = Jj.ravel()
    xy = np.array([coords(i, j) for i, j in zip(I, Jj)]); Px, Py = L * S3 / 2.0, 1.5 * L
    out = []
    for a in range(L * L):
        d = xy - xy[a]
        d[:, 0] -= Px * np.round(d[:, 0] / Px); d[:, 1] -= Py * np.round(d[:, 1] / Py)
        r = np.hypot(d[:, 0], d[:, 1])
        for b in range(a + 1, L * L):
            rr = r[b]
            if abs(rr - 1) < 1e-9: lab = 'J1par' if abs(abs(d[b, 1]) - 0.5) < 1e-9 else 'J1perp'
            elif abs(rr - S3) < 1e-9: lab = 'J2'
            elif abs(rr - 2) < 1e-9: lab = 'J3'
            elif abs(rr - np.sqrt(7)) < 1e-9: lab = 'J4'
            else: continue
            out.append((a, b, lab))
    return out, I, Jj

L = 12; N = L * L
P, I, Jj = pairs(L)
cnt = {}
for a, b, l in P: cnt[l] = cnt.get(l, 0) + 1
print('bonds per site (each bond once):', {k: v / N for k, v in sorted(cnt.items())})
rs = np.random.RandomState(7); res = []
par = (np.indices((L, L)).sum(0)) % 2
for name, J in SETS.items():
    Jd = jvec(J)
    s = rs.choice([-2, -1, 0, 1, 2], size=(L, L)).astype(float)
    Ec = energy_per_site(s, J) * N; sv = s.ravel()
    Ed = -sum(Jd[l] * sv[a] * sv[b] for a, b, l in P)
    v = rs.standard_normal((3, L, L)); v *= 2.0 / np.linalg.norm(v, axis=0)
    Evc = -0.5 * (v * nbfield(v, active(J), Jd, par)).sum()
    vf = v.reshape(3, -1); Evd = -sum(Jd[l] * vf[:, a] @ vf[:, b] for a, b, l in P)
    zz = 2.0 * zigzag_patterns(L, L)[0]; fm = 2.0 * np.ones((L, L)); zf = zz.ravel(); ff = fm.ravel()
    dE_code = energy_per_site(fm, J) - energy_per_site(zz, J)
    dE_dir = (-sum(Jd[l] * ff[a] * ff[b] for a, b, l in P) + sum(Jd[l] * zf[a] * zf[b] for a, b, l in P)) / N
    res.append((name, abs(Ec - Ed), abs(Evc - Evd), dE_code, dE_dir, TABLE4[name]))
dm = -0.085; v = rs.standard_normal((3, L, L)); v *= 2.0 / np.linalg.norm(v, axis=0)
Edm_code = -0.5 * (v * dmfield(v, par, dm)).sum(); vf = v.reshape(3, -1); pA = ((I + Jj) % 2 == 0)
Edm_dir = sum(dm * (vf[0, A] * vf[1, B] - vf[1, A] * vf[0, B])
              for a, b, l in P if l in ('J1par', 'J1perp') for A, B in [((a, b) if pA[a] else (b, a))])
print(f"{'set':11s} {'|dE| BC':>9s} {'|dE| Heis':>9s} {'FM-zz code':>10s} {'FM-zz dir':>10s} {'Table 4':>8s}")
for n, e1, e2, d1, d2, t in res: print(f"{n:11s} {e1:9.1e} {e2:9.1e} {d1:10.3f} {d2:10.3f} {t:8.2f}")
print('DM: code %.12f direct %.12f |diff| %.1e' % (Edm_code, Edm_dir, abs(Edm_code - Edm_dir)))
print('max |E_code - E_direct| (random configs, total energy, meV): %.1e' % max(max(r[1], r[2]) for r in res))
