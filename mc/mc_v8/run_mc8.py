"""run_mc8.py - FePS3-A revizyonu (PRB BY15330 Hakem 1). Cikti mc8_raw.jsonl. ASCII-only.
Z: boyut yakinsamasi, B = 0, L 24/36/48, Ising (Blume-Capel) ve Heisenberg (D 2.66), Lancon_x2 ve Amir_U222, t = T/T_N pencere uclari, 2 tohum.
T: sure yakinsamasi, L 48, Lancon_x2, ayni t, 3 kat supurme (12k + 48k), 2 tohum.
D: DM etkisi (Amirabbasi & Kratzer D = -0.34 meV, |S| = 1 -> -0.085), dm 0 / -0.085: yayimlanmis Hamiltonyen AmirDB (L 24, 4 tohum) ve Amir_U222 + D 2.66 (2 tohum).
T_N: makaledeki L = 48 C tepeleri (Tablo_uc_kisit.csv)."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fepslib3 import bcx_run
from fepslib5 import heiskd_run
QUICK = os.environ.get('QUICK') == '1'
SETS = {'Lancon_x2': (2.92, 2.92, -0.08, -1.92, 0.0), 'Amir_U222': (1.0025, -0.815, -0.31, -1.4275, 0.375)}
TN = {('I', 'Lancon_x2'): 141.074127, ('H', 'Lancon_x2'): 90.020745, ('I', 'Amir_U222'): 182.806824, ('H', 'Amir_U222'): 123.043837,
      ('P', 'AmirDB'): 96.359864}
KAMIR = {'J1par': -0.13125, 'J1perp': -0.13125}; DM = -0.085
TS = (0.75, 0.83, 0.90, 1.05, 1.103, 1.20)
EQ, ME, EQ48 = (30, 60, 30) if QUICK else (4000, 16000, 6000)
LS = (8, 12) if QUICK else (24, 36, 48)

def sd(*a):
    s = json.dumps(a); return int(sum((i + 1) * 7919 * ord(c) for i, c in enumerate(s)) % 2**31)

def task(t):
    k, mdl, n, L, tt, s, dm, f = t; T = tt * TN[(mdl, n)]; eq, me = (EQ48 if L == max(LS) else EQ) * f, ME * f
    if mdl == 'I': r = bcx_run(L, SETS[n], 2.66, T, neq=eq, nmeas=me, seed=sd(t))
    elif mdl == 'H': r = heiskd_run(L, SETS[n], 2.66, T, dm=dm, neq=eq, nmeas=me, seed=sd(t))
    else: r = heiskd_run(L, SETS['Amir_U222'], 0.2225, T, K=KAMIR, dm=dm, neq=eq, nmeas=me, seed=sd(t))
    r = {a: float(b) for a, b in r.items()}; r.update(kind=k, model=mdl, set=n, L=L, t=tt, T=T, seed=s, dm=dm, fac=f); return r

if __name__ == '__main__':
    t0 = time.time(); nproc = int(os.environ.get('SLURM_NTASKS', '1')); done = set()
    if os.path.exists('mc8_raw.jsonl'):
        for l in open('mc8_raw.jsonl'):
            r = json.loads(l); done.add((r['kind'], r['model'], r['set'], r['L'], r['t'], r['seed'], r['dm'], r['fac']))
    tZ = [('Z', m, n, L, tt, s, 0.0, 1) for L in LS[::-1] for m in ('I', 'H') for n in SETS for tt in TS for s in (1, 2)]
    tT = [('T', m, 'Lancon_x2', LS[-1], tt, s, 0.0, 3) for m in ('I', 'H') for tt in TS for s in (1, 2)]
    tD = [('D', 'P', 'AmirDB', LS[0], tt, s, d, 1) for d in (0.0, DM) for tt in TS for s in (1, 2, 3, 4)] + \
         [('D', 'H', 'Amir_U222', LS[0], tt, s, d, 1) for d in (0.0, DM) for tt in TS for s in (1, 2)]
    allt = tT + tZ + tD; tasks = [t for t in allt if t not in done]
    print('gorev %d / %d (Z %d, T %d, D %d), cekirdek %d' % (len(tasks), len(allt), len(tZ), len(tT), len(tD), nproc)); sys.stdout.flush()
    fh = open('mc8_raw.jsonl', 'a'); n = 0
    if nproc > 1:
        from multiprocessing import Pool
        pool = Pool(nproc); it = pool.imap_unordered(task, tasks, chunksize=1)
    else: it = map(task, tasks)
    for r in it:
        fh.write(json.dumps(r) + '\n'); fh.flush(); n += 1
        if n % 20 == 0: print('%d / %d  %.0f s' % (n, len(tasks), time.time() - t0)); sys.stdout.flush()
    if nproc > 1: pool.close(); pool.join()
    fh.close(); print('bitti %.0f s' % (time.time() - t0))
