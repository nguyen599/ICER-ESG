"""Means of the main comparison on the ESG-CID test splits (Table 2) and paired bootstrap intervals of gains.

For every column (corpus, metric) of the spec, the mean of every row in %, over the requirements of that corpus.
With --ci "A,B", the mean difference A - B of --ci-metric on every corpus, over the requirements that both rows
cover, with a 95% percentile interval from 10,000 paired bootstrap resamples (seed 0). By default whole reports
are resampled (cluster bootstrap), since the requirements of one report are correlated; --cluster none resamples
requirements. Also prints in how many reports A is ahead.

Usage: python -I scripts/analysis/main_table.py RESULTS_DIR --spec configs/main_table.json [--out main_table.csv]
       [--ci "ICER,Hybrid + dedup" --ci "ICER,gte-FT + dedup" ...] [--ci-metric pcov] [--cluster report]
spec: {"columns": [["test_gri", "pcov"], ..., ["test_esrs", "complete_2"]],
       "rows": [["BM25", {"test_gri": ["test_gri_std_s0_main.csv", "bm25"], "test_esrs": [...]}], ...]}
Each row names, per corpus, a result file of RESULTS_DIR and the value of its `method` column.
Metric names: pcov, segcov, complete, red, mrr, ndcg; suffix _2 restricts to the dispersed subset (delta >= 2).
Prints the table of means and, with --out, writes one row per (row, corpus, metric).
"""
import argparse
import json
import os

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval, n_better  # noqa: E402

_cache = {}


def load(results_dir, fname, method):
    key = os.path.join(results_dir, fname)
    if key not in _cache:
        _cache[key] = pd.read_csv(key) if os.path.exists(key) else None
    df = _cache[key]
    if df is None:
        return None
    d = df[df.method == method]
    return d.drop_duplicates('rid').set_index('rid') if len(d) else None


def vec(df, m):
    if m.endswith('_2'):
        return df.loc[df.delta >= 2, m[:-2]]
    return df[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--ci', action='append', default=[], help='"Row A,Row B": interval of the gain of A over B')
    ap.add_argument('--ci-metric', default='pcov')
    ap.add_argument('--n-boot', type=int, default=10000)
    ap.add_argument('--cluster', choices=['report', 'none'], default='report')
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    cols = [tuple(c) for c in spec['columns']]
    data = {name: {corp: load(a.results, f, m) for corp, (f, m) in src.items()} for name, src in spec['rows']}
    mean = {}
    for name, d in data.items():
        for corp, m in cols:
            df = d.get(corp)
            base = m[:-2] if m.endswith('_2') else m
            mean[name, corp, m] = 100 * float(vec(df, m).mean()) if df is not None and base in df.columns else np.nan

    head = ' '.join(f'{c[5:] if c.startswith("test_") else c}:{m}'[:11].rjust(11) for c, m in cols)
    print(f'{"":28s} {head}')
    for name in data:
        cells = [('--' if np.isnan(v) else f'{v:.1f}').rjust(11) for v in (mean[name, c, m] for c, m in cols)]
        print(f'{name[:28]:28s} ' + ' '.join(cells))

    for pair in a.ci:
        x_name, y_name = [t.strip() for t in pair.split(',')]
        for corp in dict.fromkeys(c for c, _ in cols):
            x, y = data[x_name].get(corp), data[y_name].get(corp)
            if x is None or y is None:
                continue
            common = x.index.intersection(y.index)
            d = (vec(x.loc[common], a.ci_metric) - vec(y.loc[common], a.ci_metric)).dropna()
            rep = (x if 'report' in x.columns else y).report.reindex(d.index).to_numpy()
            groups = rep if a.cluster == 'report' else None
            m, lo, hi = interval(d.to_numpy(), groups, a.n_boot)
            nb, nr = n_better(d.to_numpy(), rep)
            print(f'{x_name} - {y_name} on {corp} ({a.ci_metric}, n={len(d)}): {100 * m:+.1f} '
                  f'[{100 * lo:+.1f}, {100 * hi:+.1f}]; ahead in {nb} of {nr} reports')

    if a.out:
        pd.DataFrame([dict(row=name, corpus=c, metric=m, mean=mean[name, c, m]) for name in data for c, m in cols]
                     ).to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
