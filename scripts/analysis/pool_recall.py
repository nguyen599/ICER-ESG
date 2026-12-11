"""Candidate recall (Table S16, column Pool): share of gold pages in the top 50 of each ranker and in ICER's
initial candidate pool, from the cached pools; and the oracle bounds of Section S14: PCov@k of the k chunks of
the pool that reach the most gold pages (one chunk per gold page in the pool), and of the whole report
(min(k, gold pages) / gold pages).

Usage: python -I scripts/analysis/pool_recall.py OUT --corpus test_esrs --variant std_s0 [--n 50] [--k 10]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from scripts.selection.run_select import gold_of, load_pools  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', default='test_esrs')
    ap.add_argument('--variant', default='std_s0')
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--k', type=int, default=10)
    a = ap.parse_args()
    O = a.out
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only]
    P = load_pools(O, a.corpus, a.variant)
    out = {k: [] for k in ['bm25', 'dense', 'hybrid', 'hybrid_ce', 'icer_pool']}
    oracle = {'pool': [], 'report': []}
    size = []
    for r in reqs.itertuples():
        if r.rid not in P:
            continue
        rec, gold = P[r.rid], gold_of(r)
        lists = {k: rec[k][:a.n] for k in ['bm25', 'dense', 'hybrid']}
        lists['hybrid_ce'] = sorted(rec['hybrid'], key=lambda u: -rec['ce_title'][u])[:a.n]
        lists['icer_pool'] = rec['pool']
        for k, lst in lists.items():
            out[k].append(len({page_of[u] for u in lst} & gold) / len(gold))
        size.append(len(rec['pool']))
        n_in = len({page_of[u] for u in rec['pool']} & gold)
        oracle['pool'].append(min(a.k, n_in) / len(gold))
        oracle['report'].append(min(a.k, len(gold)) / len(gold))
    print(a.corpus, len(size), 'requirements; mean pool size', round(float(np.mean(size)), 1))
    for k, v in out.items():
        print(f'{k:10s} {100 * np.mean(v):.1f}')
    for k, v in oracle.items():
        print(f'oracle PCov@{a.k} from the {k}: {100 * np.mean(v):.1f}')


if __name__ == '__main__':
    main()
