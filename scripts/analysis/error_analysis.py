"""Error analysis (Section S14): why ICER misses gold page runs of dispersed requirements.

Every gold page run of a dispersed requirement (delta >= 2) that the ICER set does not reach is assigned
to the first matching cause:
  no_text     the run's pages hold fewer than --min-chars characters in the text layer (charts, images)
  not_in_pool no chunk of the run is in the initial candidate pool
  low_rel     the run's best pool chunk, by max_a r(a,c), ranks below every selected chunk
  selection   otherwise: relevant enough, but coverage preferred other chunks
A requirement is budget-limited when it has more gold pages than chunks (n_gold > k).
Usage: python -I scripts/analysis/error_analysis.py OUT --corpus test_esrs --variant std_s0 --aspects aspects_qwen35_std_s0.json
       --platt platt_tune_std_s0_rank.json --icer results/test_esrs_std_s0_rr2.csv [--gamma 0.5]
Writes OUT/results/{corpus}_errors.csv (one row per missed run) and prints the shares.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import runs  # noqa: E402
from icer.prior import load_contexts  # noqa: E402
from scripts.selection.run_select import Req, gold_of, load_pools  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', default='test_esrs')
    ap.add_argument('--variant', default='std_s0')
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--platt', required=True)
    ap.add_argument('--icer', required=True)
    ap.add_argument('--method', default='icer_R2')
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--min-chars', type=int, default=200)
    a = ap.parse_args()
    O = a.out
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    nchar = dict(zip(corpus.uid, corpus.n_char))
    text_chars = corpus[~corpus.is_index].groupby(['report', 'page']).n_char.sum().to_dict()
    aux = pickle.load(open(f'{O}/emb/aux_bge-m3.pkl', 'rb'))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only & (reqs.delta >= 2)]
    P = load_pools(O, a.corpus, a.variant)
    aspects = json.load(open(f'{O}/{a.aspects}'))
    pl = json.load(open(f'{O}/{a.platt}'))
    ctxs = load_contexts(O, a.corpus, corpus, aux, 'text')
    df = pd.read_csv(f'{O}/{a.icer}')
    sel = dict(zip(df[df.method == a.method].rid, df[df.method == a.method].sel))
    rows, n_req = [], 0
    for r in reqs.itertuples():
        if r.rid not in sel or r.rid not in P:
            continue
        asp = aspects.get(r.unit) or []
        if not asp:
            continue
        n_req += 1
        S = str(sel[r.rid]).split()
        spages = {page_of[u] for u in S}
        gold = gold_of(r)
        q = Req(r, P[r.rid], asp, pl, ctxs[r.report], page_of, nchar, aux, w0=0.0, gamma=a.gamma)
        best = q.R.max(axis=0)  # max_a r(a, c) of every pool chunk
        idx = {u: j for j, u in enumerate(q.pool)}
        sel_best = [best[idx[u]] for u in S if u in idx]
        floor = min(sel_best) if sel_best else np.inf
        for run in runs(gold):
            if spages & set(run):
                continue
            chars = sum(text_chars.get((r.report, p), 0) for p in run)
            js = [j for j, u in enumerate(q.pool) if page_of[u] in set(run)]
            if chars < a.min_chars * len(run):
                cause = 'no_text'
            elif not js:
                cause = 'not_in_pool'
            elif best[js].max() < floor:
                cause = 'low_rel'
            else:
                cause = 'selection'
            rows.append(dict(rid=r.rid, delta=r.delta, n_gold=r.n_gold, budget=bool(r.n_gold > a.k), run=' '.join(map(str, run)),
                             cause=cause, best_r=float(best[js].max()) if js else np.nan, floor=float(floor)))
    E = pd.DataFrame(rows)
    os.makedirs(f'{O}/results', exist_ok=True)
    E.to_csv(f'{O}/results/{a.corpus}_errors.csv', index=False)
    print(a.corpus, 'dispersed requirements', n_req, 'with a missed run', E.rid.nunique(), 'missed runs', len(E))
    print((E.cause.value_counts(normalize=True) * 100).round(1).to_string())
    print('budget-limited requirements among those with a missed run (%):',
          round(100 * E.drop_duplicates('rid').budget.mean(), 1))


if __name__ == '__main__':
    main()
