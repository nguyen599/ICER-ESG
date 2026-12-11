"""Oracle-pool analysis (Section S14): what ICER gains when every gold page is in the candidate pool, and why.

Compares the run on the oracle pool (run_select.py --tag oracle) with the run on the same scores without the
appended gold chunks (--tag oracle_base --drop-added), both with --dump-sel icer0, and reports:
  - the PCov@10 of each method on both pools, with the gain and its 95% paired bootstrap interval (reports resampled);
  - where the appended gold chunks rank in the pool by their best aspect logit of the cross-encoder, against the
    gold chunks that retrieval found;
  - how many appended chunks ICER (R=0) selects, and whether the newly reached gold pages come from them or from
    chunks already in the pool.

Usage: python -I scripts/analysis/oracle_pool.py OUT --corpus test_gri [--variant std_s0g] [--n-boot 10000]
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval  # noqa: E402

ICER = 'icer0_l0.1_b0.5-0.25-0.25'
METHODS = [ICER, 'cov_page', 'cov_chunk', 'topk_aspect_rel', 'hybrid_dedup', 'hybrid_ce_dedup', 'pool']


def gold_of(reqs, rid):
    return set(map(int, str(reqs.loc[rid, 'gold_pages']).split()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--variant', default='std_s0g')
    ap.add_argument('--n-boot', type=int, default=10000)
    a = ap.parse_args()
    O, c, v = a.out, a.corpus, a.variant
    corpus = pd.read_parquet(f'{O}/corpus/{c}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    reqs = pd.read_parquet(f'{O}/reqs.parquet').set_index('rid')
    pools = {}
    for f in sorted(glob.glob(f'{O}/pools/{c}_{v}.*.pkl')) or [f'{O}/pools/{c}_{v}.pkl']:
        pools.update(pickle.load(open(f, 'rb')))
    res = {t: pd.read_csv(f'{O}/results/{c}_{v}_{t}.csv') for t in ('oracle', 'oracle_base')}
    sel = {t: pickle.load(open(f'{O}/results/{c}_{v}_{t}_sel.pkl', 'rb')) for t in ('oracle', 'oracle_base')}

    print(f'== {c}: {res["oracle"].rid.nunique()} requirements')
    print(f'{"method":28s} {"base":>6s} {"oracle":>6s} {"gain":>6s}  95% interval')
    for m in METHODS:
        b, o = (res[t][res[t].method == m].drop_duplicates('rid').set_index('rid') for t in ('oracle_base', 'oracle'))
        d = (o.pcov - b.pcov.reindex(o.index)).dropna()
        mean, lo, hi = interval(d.to_numpy(), o.report.reindex(d.index).to_numpy(), a.n_boot)
        print(f'{m:28s} {100 * b.pcov.mean():6.1f} {100 * o.pcov.mean():6.1f} {100 * mean:+6.1f}  [{100 * lo:+.1f}, {100 * hi:+.1f}]')

    rank_add, rank_gold, top_add, top_gold = [], [], 0, 0
    n_add = n_req = n_sel = 0
    for rid, rec in pools.items():
        add = set(rec.get('added') or [])
        if not add or rec['ce_asp'].shape[0] == 0:
            continue
        n_req += 1
        n_add += len(add)
        gold = gold_of(reqs, rid)
        s = rec['ce_asp'].max(0)  # best aspect logit of each pool chunk
        rk = np.empty(len(s), int)
        rk[np.argsort(-s, kind='stable')] = np.arange(len(s))
        for i, u in enumerate(rec['pool']):
            if u in add:
                rank_add.append(rk[i] / max(1, len(s) - 1)); top_add += rk[i] < 10
            elif page_of[u] in gold:
                rank_gold.append(rk[i] / max(1, len(s) - 1)); top_gold += rk[i] < 10
        n_sel += len(set(sel['oracle'].get(rid, {}).get(ICER, {}).get('sel', [])) & add)
    print(f'{n_req} requirements have gold chunks outside the pool; {n_add} chunks appended')
    if rank_add and rank_gold:
        print(f'median relative rank by best aspect logit (0 = best chunk of the pool): appended gold '
              f'{np.median(rank_add):.2f}, gold found by retrieval {np.median(rank_gold):.2f}')
        print(f'share in the top 10 of the pool by that logit: appended gold {100 * top_add / len(rank_add):.1f}%, '
              f'gold found by retrieval {100 * top_gold / len(rank_gold):.1f}%')
    via_add = via_pool = lost = 0
    for rid, s in sel['oracle'].items():
        if ICER not in s or rid not in sel['oracle_base']:
            continue
        gold, add = gold_of(reqs, rid), set(pools[rid].get('added') or [])
        so, sb = s[ICER]['sel'], sel['oracle_base'][rid][ICER]['sel']
        po, pb = {page_of[u] for u in so} & gold, {page_of[u] for u in sb} & gold
        for pg in po - pb:
            if any(page_of[u] == pg and u in add for u in so):
                via_add += 1
            else:
                via_pool += 1
        lost += len(pb - po)
    print(f'ICER (R=0) selects {n_sel} of the {n_add} appended chunks; gold pages reached only on the oracle pool: '
          f'{via_add} through appended chunks, {via_pool} through chunks already in the pool; gold pages lost: {lost}')


if __name__ == '__main__':
    main()
