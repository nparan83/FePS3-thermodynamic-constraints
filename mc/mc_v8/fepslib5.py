"""fepslib5.py - FePS3 MC v8: heiskd_run = fepslib4.heisk_run + en yakin komsu Dzyaloshinskii-Moriya (D || z).
H = -sum_bag J Si.Sj + sum_bag K (Si.Sj)^2 + dm sum_{A-B bag} z.(S_A x S_B) - D sum (Siz)^2 - h sum Siz (bag basina bir kez).
A alt orgusu par = (i + j) % 2 == 0; DM tum J1 baglarinda (J1par, J1perp). dm = 0 -> heisk_run ile ayni RNG dizisi ve sonuc.
ASCII-only, yalniz numpy."""
import numpy as np
from fepslib2 import active, jvec, colors, zigzag_patterns, KB, NB
from fepslib3 import nbfield, _obs
from fepslib4 import _blk, _kdot, _kdiff
NB_J1 = {p: [(di, dj) for di, dj, l in NB[p] if l in ('J1par', 'J1perp')] for p in (0, 1)}

def dmfield(s, par, dm):
    """-dE/dS_i (x, y) bileseni; A: dm (-S_j^y, S_j^x), B: dm (S_j^y, -S_j^x)."""
    f = np.zeros_like(s)
    if dm == 0.0: return f
    for p, sg in ((0, 1.0), (1, -1.0)):
        sx = np.zeros(s.shape[1:]); sy = np.zeros(s.shape[1:])
        for di, dj in NB_J1[p]:
            sj = np.roll(np.roll(s, -di, -2), -dj, -1); sx += sj[0]; sy += sj[1]
        f[0] = np.where(par == p, -sg * dm * sy, f[0]); f[1] = np.where(par == p, sg * dm * sx, f[1])
    return f

def heiskd_run(L, J, D, T, h=0.0, K=None, dm=0.0, Smag=2.0, neq=2000, nmeas=8000, seed=1, every=2, start='zz', dlt=0.6):
    rs = np.random.RandomState(seed); nb = active(J); Jd = jvec(J)
    i, j = np.indices((L, L)); par = (i + j) % 2; pats = [p for p in zigzag_patterns(L, L) if p is not None]
    assert len(pats) == 3
    K = K or {}; nbk = {p: [(di, dj, l, K[l]) for di, dj, l in nb[p] if K.get(l, 0.0) != 0.0] for p in (0, 1)}; useK = any(nbk[p] for p in (0, 1))
    s = np.zeros((3, L, L)); s[2] = Smag * (pats[0] if start == 'zz' else np.ones((L, L)))
    cols = colors(L, L, J); N = L * L; beta = 1.0 / (KB * T); El, Ml, Zl = [], [], []; acc_n = acc_t = 0
    fld = lambda s: nbfield(s, nb, Jd, par) + dmfield(s, par, dm)
    for sw in range(neq + nmeas):
        for cm in cols:
            for mv in (0, 1):
                f = fld(s); f[2] += h; old = s[:, cm]; n = old.shape[1]
                if mv == 0:
                    new = old + dlt * Smag * rs.standard_normal((3, n)); new *= Smag / np.linalg.norm(new, axis=0)
                else:
                    new = old.copy(); new[2] = -new[2]
                dE = -((new - old) * f[:, cm]).sum(0) - D * (new[2]**2 - old[2]**2)
                if useK:
                    nf = s.copy(); nf[:, cm] = new; dE = dE + _kdiff(s, nf, nbk, par, cm)
                acc = rs.random_sample(n) < np.exp(-beta * np.clip(dE, 0, None)); s[:, cm] = np.where(acc, new, old)
                if mv == 0: acc_n += acc.sum(); acc_t += n
        if sw < neq and sw % 50 == 49:
            a = acc_n / max(acc_t, 1); dlt = min(2.0, max(0.02, dlt * (1.15 if a > 0.5 else 0.87))); acc_n = acc_t = 0
        if sw >= neq and (sw - neq) % every == 0:
            f = fld(s); eK = 0.5 * _kdot(s, nbk, par).sum() if useK else 0.0
            El.append((-0.5 * (s * f).sum() + eK - D * (s[2]**2).sum() - h * s[2].sum()) / N); Ml.append(s[2].mean())
            Zl.append(max(abs((s[2] * p).mean()) for p in pats))
    r = _obs(El, Ml, Zl, N, T); r['dlt'] = dlt; r['m_se'] = _blk(Ml); r['e_se'] = _blk(El)
    return r
