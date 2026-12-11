"""Downstream QA table (Section 6.3, Table S11): tune the abstention threshold theta on a seeded 20% of the
questions and report every retriever on the remaining 80%.

ICER abstains ("Not answerable") when the weighted coverage of its set, sum_a w_a cov_a(S), is below theta;
the other retrievers abstain only when the reader does. theta maximizes the generalized F1 on the tuning
20% (ties: the smaller theta; theta = 0 never abstains).
Usage: python -I scripts/qa/downstream.py EXT --corpus mmesg --reader results/mmesg_reader_base.csv results/mmesg_reader_icer.csv
         --abstain ICER [--grid 0,0.5,0.6,0.7,0.8,0.85,0.9] [--frac 0.2] [--seed 0] [--docs results/mmesg_q_main.csv]
Writes EXT/results/{corpus}_downstream.csv (one row per retriever, metrics in %) and prints, on the reported 80%,
the AUROC of low weighted coverage as a detector of unanswerable questions for every abstaining method, and the
accuracy difference between every abstaining method and every other retriever; with --docs (a result file with
rid and report columns), also its 95% interval from 10,000 bootstrap resamples of the documents.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval  # noqa: E402
from icer.qa_eval import NA, bench_of, score, summarize  # noqa: E402


def abstain(df, theta, bench):
    d = df.copy()
    m = d.wcov.astype(float) < theta
    d.loc[m, 'pred'] = NA
    d.loc[m, 'score'] = [score(r.answer, NA, r.fmt, bench) for r in d[m].itertuples()]
    return d


def metrics(df):
    return summarize(df.to_dict('records'))


def auroc(pos, neg):
    """Probability that a random positive scores above a random negative (ties count one half)."""
    s = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    n1, n0 = len(pos), len(neg)
    return (s[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', default='mmesg')
    ap.add_argument('--reader', nargs='+', required=True)
    ap.add_argument('--abstain', nargs='+', default=['ICER'])
    ap.add_argument('--grid', default='0,0.5,0.6,0.7,0.8,0.85,0.9')
    ap.add_argument('--frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--docs', default='', help='result file (relative to EXT) with rid and report, for intervals')
    a = ap.parse_args()
    O, bench = a.out, bench_of(a.corpus)
    df = pd.concat([pd.read_csv(f'{O}/{p}', keep_default_na=False, dtype={'pred': str, 'answer': str, 'fmt': str})
                    for p in a.reader], ignore_index=True)
    df['score'] = df.score.astype(float)
    df['n_ev'] = df.n_ev.astype(int)
    df = df.drop_duplicates(['rid', 'method'], keep='last')
    common = set.intersection(*[set(g.rid) for _, g in df.groupby('method')])
    df = df[df.rid.isin(common)]
    rids = np.array(sorted(common))
    perm = np.random.default_rng(a.seed).permutation(len(rids))
    tune = set(rids[perm[:int(round(a.frac * len(rids)))]])
    grid = [float(x) for x in a.grid.split(',')]
    print(len(rids), 'questions in every retriever;', len(tune), 'for tuning theta')
    rows, test, chosen = [], df[~df.rid.isin(tune)], {}
    for m in a.abstain:  # can low weighted coverage tell unanswerable questions apart?
        g = test[test.method == m]
        wc, un = g.wcov.astype(float).to_numpy(), (g.answer == NA).to_numpy()
        print(f'{m}: AUROC of low weighted coverage for unanswerable questions {auroc(-wc[un], -wc[~un]):.3f} '
              f'(mean weighted coverage {wc[~un].mean():.3f} answerable, {wc[un].mean():.3f} unanswerable; '
              f'{int(un.sum())} of {len(un)} unanswerable)')
    for m in a.abstain:
        tu = df[df.rid.isin(tune) & (df.method == m)]
        f1 = {t: metrics(abstain(tu, t, bench))['f1'] for t in grid}
        chosen[m] = max(grid, key=lambda t: (round(f1[t], 6), -t))
        print(m, 'tuning F1 by theta', {t: round(v, 1) for t, v in f1.items()}, '-> theta', chosen[m])
    for m, g in test.groupby('method', sort=False):
        if m in chosen:
            rows.append(dict(method=f'{m} without abstention', theta=np.nan) | metrics(g))
            g = abstain(g, chosen[m], bench)
            test = pd.concat([test[test.method != m], g])
        rows.append(dict(method=m, theta=chosen.get(m, np.nan)) | metrics(g))
    R = pd.DataFrame(rows)
    os.makedirs(f'{O}/results', exist_ok=True)
    R.to_csv(f'{O}/results/{a.corpus}_downstream.csv', index=False)
    print(R.round(1).to_string(index=False))
    piv = test.pivot(index='rid', columns='method', values='score')
    docs = None
    if a.docs:
        docs = pd.read_csv(f'{O}/{a.docs}', usecols=['rid', 'report']).drop_duplicates('rid').set_index('rid').report
    for m in chosen:
        for b in piv.columns:
            if b != m:
                d = (piv[m] - piv[b]).dropna()
                ci = ''
                if docs is not None:
                    _, lo, hi = interval(d.to_numpy(), docs.reindex(d.index).to_numpy())
                    ci = f' [{100 * lo:+.1f}, {100 * hi:+.1f}]'
                print(f'acc {m} - {b}: {100 * d.mean():+.1f}{ci}')


if __name__ == '__main__':
    main()
