"""Data for the gain-by-dispersion and ESRS-topic figures.

gain:   python -I scripts/analysis/fig_gain_topics_data.py gain RESDIR --icer 'test_{c}_X.csv:icer_R2' --base 'test_{c}_std_s0_main.csv:hybrid_dedup' --out gain.csv
        Paired difference (points) of PCov@10 and Complete@10 by delta (1, 2, 3, >=4) on TEST-GRI and TEST-ESRS,
        with 95% percentile intervals from 10,000 bootstrap resamples of the reports (seed 0), as +/- errors.
topics: python -I scripts/analysis/fig_gain_topics_data.py topics RESDIR --row 'Name=file:method' ... --out topics.csv
        PCov@10 on TEST-ESRS by topic; the first --row is plotted at the top (y = number of rows - 1).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval  # noqa: E402

TOPICS = ['ESRS 2', 'E1', 'E2', 'E3', 'E4', 'E5', 'S1', 'S2', 'S3', 'S4', 'G1']


def load(resdir, spec, corpus=None):
    f, m = spec.rsplit(':', 1)
    if corpus:
        f = f.replace('{c}', corpus)
    d = pd.read_csv(f'{resdir}/{f}')
    return d[d.method == m].drop_duplicates('rid').set_index('rid')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['gain', 'topics'])
    ap.add_argument('resdir')
    ap.add_argument('--icer')
    ap.add_argument('--base')
    ap.add_argument('--row', action='append', default=[])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.what == 'gain':
        out = {d: {'delta': d} for d in [1, 2, 3, 4]}
        for c, short in [('gri', 'gri'), ('esrs', 'esrs')]:
            x, y = load(a.resdir, a.icer, c), load(a.resdir, a.base, c)
            ix = x.index.intersection(y.index)
            x, y = x.loc[ix], y.loc[ix]
            dl = np.minimum(x.delta.to_numpy(), 4)
            rep = x.report.to_numpy()
            for met, nm in [('pcov', 'pcov'), ('complete', 'cmpl')]:
                diff = 100 * (x[met].to_numpy() - y[met].to_numpy())
                for d in [1, 2, 3, 4]:
                    v = diff[dl == d]
                    _, lo, hi = interval(v, rep[dl == d])
                    out[d][f'{nm}_{short}'] = round(v.mean(), 2)
                    out[d][f'{nm}_{short}_ep'] = round(hi - v.mean(), 2)
                    out[d][f'{nm}_{short}_em'] = round(v.mean() - lo, 2)
                    out[d][f'n_{short}'] = len(v)
        df = pd.DataFrame(list(out.values()))
    else:
        rows = []
        n = len(a.row)
        for k, spec in enumerate(a.row):
            name, src = spec.split('=', 1)
            x = load(a.resdir, src)
            for i, t in enumerate(TOPICS):
                v = x[x.topic == t].pcov
                rows.append(dict(x=i, y=n - 1 - k, v=round(100 * v.mean(), 1), ph=0, name=name, n=len(v)))
        df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.to_string())


if __name__ == '__main__':
    main()
