"""Table 2 of the article: Monte Carlo vs exact uniform susceptibility of isolated periodic chains (48 sites).
Reads chain_test_summary.csv (written by chain_test.py) and prints, for each chain type and temperature,
the mean of the two seeds relative to the exact value, and the largest |deviation| per chain type."""
import os
import pandas as pd
d = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chain_test_summary.csv'))
g = d.groupby(['kind', 'J', 'D', 'T']).agg(mc=('chi_mc', 'mean'), ex=('chi_exact', 'first'), n=('seed', 'count')).reset_index()
g['dev_pct'] = 100 * (g.mc / g.ex - 1)
print(g.to_string(index=False, float_format=lambda x: f'{x:.4g}'))
print()
for (k, J), s in g.groupby(['kind', 'J']):
    print(f'{k:4s} J = {J:+.1f} meV: largest |deviation| = {s.dev_pct.abs().max():.2f} % at T = {list(s["T"])} K')
