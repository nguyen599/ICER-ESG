"""Stratified sample of the unpooled pages of the labelled requirements, for the verified evaluation (Section 6.5).

Population: pairs of priority 1 in OUT/verify/{corpus}_pairs.parquet (verify_pool.py: pages of a sampled requirement
that no method, gold page or neighbour pools), with text. Strata: split x judge label (Yes / Partly / other). Within
each stratum a simple random sample of size min(N_h, n_h); pi = n_h / N_h is the inclusion probability, and the
reference labels of these pages enter verified_eval.py with weight 1 / pi. Writes rid, page, corpus, stratum, N_h, n_h,
pi.

Usage: python -I scripts/verification/sample_unpooled.py PAIRS_DIR JUDGE_DIR OUT.csv [--judge gemma4] [--n-yes 150] [--n-partly 75]
       [--n-other 75] [--seed 4]
JUDGE_DIR holds the judge files test_*_{judge}.*.jsonl of judge_pages.py (every priority-1 pair must be labelled).
"""
import argparse
import glob

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('pairs')
ap.add_argument('gemma')
ap.add_argument('out')
ap.add_argument('--n-yes', type=int, default=150)
ap.add_argument('--n-partly', type=int, default=75)
ap.add_argument('--n-other', type=int, default=75)
ap.add_argument('--seed', type=int, default=4)
ap.add_argument('--judge', default='gemma4')
a = ap.parse_args()
G = pd.concat([pd.read_json(f, lines=True) for f in glob.glob(f'{a.gemma}/test_*_{a.judge}.*.jsonl')])
G = G.dropna(subset=['label']).drop_duplicates(['rid', 'page'], keep='last').set_index(['rid', 'page']).label
rng = np.random.default_rng(a.seed)
size = {'Yes': a.n_yes, 'Partly': a.n_partly, 'other': a.n_other}
rows = []
for c in ['test_gri', 'test_esrs']:
    P = pd.read_parquet(f'{a.pairs}/{c}_pairs.parquet', columns=['rid', 'page', 'prio', 'has_text', 'sample'])
    U = P[(P.prio == 1) & P.has_text & P['sample']].copy()
    lab = [G.get((r, int(p))) for r, p in zip(U.rid, U.page)]
    miss = sum(x is None for x in lab)
    if miss:
        raise SystemExit(f'{c}: {miss} of {len(U)} priority-1 pairs have no judge label yet')
    U['stratum'] = [x if x in ('Yes', 'Partly') else 'other' for x in lab]
    for h, g in U.groupby('stratum'):
        n = min(len(g), size[h])
        take = g.iloc[np.sort(rng.choice(len(g), n, replace=False))]
        rows += [dict(rid=r.rid, page=int(r.page), corpus=c, stratum=h, N_h=len(g), n_h=n, pi=n / len(g))
                 for r in take.itertuples()]
        print(f'{c} {h:7s} N_h {len(g):6d} n_h {n:4d} pi {n / len(g):.4f}')
S = pd.DataFrame(rows)
S.to_csv(a.out, index=False)
print(len(S), 'pages sampled ->', a.out)
