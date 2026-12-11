"""Paired gains with 95% intervals from a cluster bootstrap over documents, for any two result files.

Each --pair "A=B" names two runs as FILE:METHOD (files relative to RESULTS_DIR); the gain A - B of --metric is
averaged over the items (requirements or questions) that both runs score, and whole documents (the `report`
column, or the mapping rid -> report of --docs) are resampled 10,000 times (seed 0). Used for the intervals of
Section 6.4 (ClimRetrieve, MMESGBench, MMLongBench-Doc) and the reader accuracy on MMLongBench-Doc.

Usage: python -I scripts/analysis/gain_ci.py RESULTS_DIR --pair "climr_q_rr2.csv:icer_R2=climr_q_main.csv:hybrid_dedup" ...
       [--metric pcov] [--docs climr_q_main.csv] [--n-boot 10000]
Reader files (reader.py) have the metric `score` and no report column: pass --metric score --docs FILE.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval, n_better  # noqa: E402


def load(res, spec, metric):
    f, m = spec.rsplit(':', 1)
    d = pd.read_csv(os.path.join(res, f), keep_default_na=False, na_values=[''], dtype={'pred': str, 'answer': str})
    d = d[d.method == m].drop_duplicates('rid', keep='last').set_index('rid')
    if not len(d):
        raise SystemExit(f'no rows for {spec}')
    return d[metric].astype(float), (d.report if 'report' in d.columns else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--pair', action='append', required=True, help='"FILE:METHOD=FILE:METHOD": gain of the first')
    ap.add_argument('--metric', default='pcov')
    ap.add_argument('--docs', default='', help='result file with rid and report columns, for files without report')
    ap.add_argument('--n-boot', type=int, default=10000)
    a = ap.parse_args()
    docs = None
    if a.docs:
        d = pd.read_csv(os.path.join(a.results, a.docs), usecols=['rid', 'report'])
        docs = d.drop_duplicates('rid').set_index('rid').report
    for pair in a.pair:
        sa, sb = pair.split('=')
        (xa, ra), (xb, rb) = load(a.results, sa, a.metric), load(a.results, sb, a.metric)
        diff = (xa - xb.reindex(xa.index)).dropna()
        rep = ra if ra is not None else rb if rb is not None else docs
        if rep is None:
            raise SystemExit('no report column: pass --docs')
        groups = rep.reindex(diff.index).to_numpy()
        m, lo, hi = interval(diff.to_numpy(), groups, a.n_boot)
        nb, nd = n_better(diff.to_numpy(), groups)
        print(f'{sa} - {sb} ({a.metric}, n={len(diff)}, {nd} documents): {100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]; '
              f'ahead in {nb} documents')


if __name__ == '__main__':
    main()
