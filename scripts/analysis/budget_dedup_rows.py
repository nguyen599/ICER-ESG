"""Token-budget rows of deduplicated rankings that are stored as ranked lists (Table S7).

Usage: python -I scripts/analysis/budget_dedup_rows.py OUT RESULTS_DIR --corpus test_gri --tok-file OUT/tokens_qwen35.parquet
       [--ircot-lists RESULTS_DIR/{corpus}_std_s0_llmbase_ircot_lists.pkl] [--rank NAME=PATH ...] [--B 4096] [--k 10]
For each list (IRCoT-style: the interleaved ranking stored by llm_baselines.py; --rank: a dense ranking, rid -> top-100
uids, such as OUT/rank/{corpus}_gte-ft.pkl), keeps the first chunk of each page and fills the budget B in that order
with the exact token counts (rows tokx_{name}_dedup). The rows {name}_dedup_k{k} repeat the ten-chunk deduplicated
selection and must equal the published rows (ircot_dedup, {name}_dedup) as a check.
Writes RESULTS_DIR/{corpus}_budget_dedup.csv in the format of the other result files (one row per requirement and
method, with the set metrics, tokens and the selection).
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
    ap.add_argument('results')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--tok-file', required=True)
    ap.add_argument('--ircot-lists', default='')
    ap.add_argument('--rank', action='append', default=[], help='NAME=PATH of a pickled ranking rid -> uids')
    ap.add_argument('--B', type=int, default=4096)
    ap.add_argument('--k', type=int, default=10)
    a = ap.parse_args()
    corpus = pd.read_parquet(f'{a.out}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    tf = pd.read_parquet(a.tok_file)
    ntok = dict(zip(tf.uid, tf.ntok))
    reqs = pd.read_parquet(f'{a.out}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only & reqs.gold_pages.notna()]
    lists = {}
    if a.ircot_lists:
        L = pickle.load(open(a.ircot_lists.format(corpus=a.corpus), 'rb'))
        lists['ircot'] = {rid: v['ircot'] for rid, v in L.items()}
    for x in a.rank:
        name, path = x.split('=', 1)
        lists[name] = pickle.load(open(path.format(corpus=a.corpus), 'rb'))
    rows = []
    for r in reqs.itertuples():
        for name, Ls in lists.items():
            if r.rid not in Ls:
                continue
            order = list(dict.fromkeys(Ls[r.rid]))
            pages = [page_of[u] for u in order]
            dd = [order[i] for i in dedup_rank(range(len(order)), pages, len(order))]
            for method, sel in [(f'{name}_dedup_k{a.k}', dd[:a.k]),
                                (f'tokx_{name}_dedup', [dd[i] for i in fill_budget(range(len(dd)), np.array([float(ntok[u]) for u in dd]), a.B)])]:
                m = set_metrics([page_of[u] for u in sel], None, gold_of(r), len(sel))
                rows.append(dict(rid=r.rid, report=r.report, delta=r.delta, n_gold=r.n_gold, method=method, **m,
                                 tokens=float(sum(ntok[u] for u in sel)), sel=' '.join(sel)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.results, f'{a.corpus}_budget_dedup.csv'), index=False)
    print(D.groupby('method')[['pcov', 'complete', 'n_sel', 'tokens']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
