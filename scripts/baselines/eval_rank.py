"""Evaluate cached single-model rankings (out/rank/{corpus}_{name}.pkl: rid -> top-100 uids) as Table 2 rows.

Usage: python -I scripts/baselines/eval_rank.py OUT --corpus test_gri --names gte,qwen3emb,gte-ft [--index-reqs]
Writes OUT/results/{corpus}_rank_{name}.csv with methods {name}, {name}_dedup, tok_{name}.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.core import dedup_rank, fill_budget, set_metrics  # noqa: E402
from scripts.selection.run_select import gold_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--names', required=True)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--B', type=int, default=4096)
    ap.add_argument('--index-reqs', action='store_true')
    a = ap.parse_args()
    O, K = a.out, a.k
    c = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(c.uid, c.page))
    nchar = dict(zip(c.uid, c.n_char))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & (reqs.index_only == a.index_reqs)]
    for name in a.names.split(','):
        rk = pickle.load(open(f'{O}/rank/{a.corpus}_{name}.pkl', 'rb'))
        rows = []
        for r in reqs.itertuples():
            if r.rid not in rk:
                continue
            order = list(rk[r.rid])
            pages = [page_of[u] for u in order]
            base = dict(rid=r.rid, report=r.report, split=r.split, delta=r.delta, n_gold=r.n_gold, topic=r.topic)
            g = gold_of(r)
            L = np.array([nchar[u] / 4.0 for u in order])
            for meth, sel in ((name, order[:K]),
                              (f'{name}_dedup', [order[i] for i in dedup_rank(range(len(order)), pages, K)]),
                              (f'tok_{name}', [order[i] for i in fill_budget(range(len(order)), L, a.B)])):
                rows.append({**base, 'method': meth, **set_metrics([page_of[u] for u in sel], pages, g, len(sel))})
        df = pd.DataFrame(rows)
        tag = '_idx' if a.index_reqs else ''
        os.makedirs(f'{O}/results', exist_ok=True)
        df.to_csv(f'{O}/results/{a.corpus}_rank_{name}{tag}.csv', index=False)
        print(a.corpus, name, len(df) // 3, 'reqs')
        print(df.groupby('method')[['pcov', 'segcov', 'complete', 'red', 'mrr', 'ndcg']].mean().mul(100).round(1).to_string())


if __name__ == '__main__':
    main()
