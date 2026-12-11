"""Data for the surrogate-fidelity figure (tuning split, frozen configuration).
(a) pairwise concordance of F and PCov@10 among the k=10 sets of one requirement, by the F gap;
(b) the per-requirement certificate of Eq. (cert) for the set ICER selects.
Usage: python -I scripts/analysis/fig_surrogate_data.py SURR_CSV FINAL_CSV OUTDIR"""
import sys

import numpy as np
import pandas as pd

surr, final, out = sys.argv[1:4]
d = pd.read_csv(surr)
d = d[(d.n == 10) & ~d.method.str.contains('tok') & d.pcov.notna() & (d.in_pool == 1)].drop_duplicates(['rid', 'F', 'pcov'])
P = []
for _, g in d.groupby('rid'):
    F, Pc = g.F.to_numpy(), g.pcov.to_numpy()
    i, j = np.triu_indices(len(g), 1)
    P.append(pd.DataFrame(dict(dF=np.abs(F[i] - F[j]), dP=np.sign(F[i] - F[j]) * (Pc[i] - Pc[j]), disp=int(g.delta.iloc[0] >= 2))))
P = pd.concat(P)
P = P[(P.dF > 1e-9) & (P.dP != 0)]
bins = [0, 0.02, 0.05, 0.1, 0.2, np.inf]
P['bin'] = pd.cut(P.dF, bins, labels=False)
rows = []
for b in range(len(bins) - 1):
    r = dict(x=b + 1)
    for disp, nm in [(0, 'd1'), (1, 'd2')]:
        x = P[(P.disp == disp) & (P.bin == b)]
        r[f'conc_{nm}'] = round(100 * (x.dP > 0).mean(), 1)
        r[f'n_{nm}'] = len(x)
    rows.append(r)
pd.DataFrame(rows).to_csv(f'{out}/surrogate_conc.csv', index=False)
for disp in [0, 1]:
    x = P[P.disp == disp]
    print('disp', disp, 'pairs', len(x), 'concordance %.1f' % (100 * (x.dP > 0).mean()))
print('all pairs', len(P), 'concordance %.1f' % (100 * (P.dP > 0).mean()))
f = pd.read_csv(final)
f = f[f.method == 'icer0_l0.1_b0.5-0.25-0.25']
f[['cert']].round(4).to_csv(f'{out}/surrogate_cert.csv', index=False)
print('cert median %.3f p5 %.3f below 1-1/e %.3f' % (f.cert.median(), f.cert.quantile(0.05), (f.cert < 1 - 1 / np.e).mean()))
