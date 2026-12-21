"""ozet8.py - mc8_raw.jsonl ozeti -> mc8_ozet.csv. F = dJ [chi(t2 T_N) - chi(t1 T_N)] (dogrudan pencere uclarinda), tohum ortalamasi ve
tohumlar arasi standart hata. dJ = J(Q) - J(0) (MF_kisitlar.csv): Lancon_x2 6.32, Amir_U222 11.175 (AmirDB icin de). ASCII-only."""
import json, sys
import numpy as np
DJ = {'Lancon_x2': 6.32, 'Amir_U222': 11.175, 'AmirDB': 11.175}
WIN = {'ana': (0.83, 1.103), 'dar': (0.90, 1.05), 'genis': (0.75, 1.20)}
R = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'mc8_raw.jsonl')]
grp = {}
for r in R:
    grp.setdefault((r['kind'], r['model'], r['set'], int(r['L']), r['dm'], int(r['fac'])), []).append(r)
rows = ['kind,model,set,L,dm,fac,window,F,F_se,nseed']
for g, rs in sorted(grp.items()):
    seeds = sorted({r['seed'] for r in rs}); chi = {(round(r['t'], 3), r['seed']): r['chi'] for r in rs}
    for w, (a, b) in WIN.items():
        v = [DJ[g[2]] * (chi[(b, s)] - chi[(a, s)]) for s in seeds if (a, s) in chi and (b, s) in chi]
        if not v: continue
        se = np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        rows.append('%s,%s,%s,%d,%g,%d,%s,%.4f,%.4f,%d' % (g + (w, np.mean(v), se, len(v))))
open('mc8_ozet.csv', 'w').write('\n'.join(rows) + '\n')
for l in rows:
    if ',ana,' in l or l.startswith('kind'): print(l)
