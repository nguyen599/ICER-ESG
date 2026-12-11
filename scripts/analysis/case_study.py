"""Case study of one requirement (Section S14, Table S12): gold page runs, which methods reach them, and why.

For every gold page run: whether BM25, Hybrid+dedup, Hybrid+CE+dedup and ICER reach it, whether the
initial candidate pool of ICER contains a chunk of it, and the aspect with the highest calibrated relevance
r(a,c) to a pool chunk of the run. Also prints the aspects (text, weight), the per-aspect coverage of the
ICER set and the rewritten queries of re-retrieval.
Usage: python -I scripts/analysis/case_study.py OUT --corpus test_esrs --variant std_s0 --aspects aspects_qwen35_std_s0.json
       --platt platt_tune_std_s0_rank.json --rid r2075 --icer results/test_esrs_std_s0_rr2.csv
       [--queries results/test_esrs_std_s0_rr2_queries.json] [--gamma 0.5] [--out case.json]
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
from icer.core import dedup_rank  # noqa: E402
from icer.prior import load_contexts  # noqa: E402
from scripts.selection.run_select import Req, gold_of, load_pools  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', default='test_esrs')
    ap.add_argument('--variant', default='std_s0')
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--platt', required=True)
    ap.add_argument('--rid', required=True)
    ap.add_argument('--icer', required=True, help='reretrieve CSV (relative to OUT) with the ICER set (method icer_R2)')
    ap.add_argument('--method', default='icer_R2')
    ap.add_argument('--queries', default='')
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--save', default='')
    a = ap.parse_args()
    O = a.out
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    nchar = dict(zip(corpus.uid, corpus.n_char))
    aux = pickle.load(open(f'{O}/emb/aux_bge-m3.pkl', 'rb'))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    r = next(reqs[(reqs.corpus == a.corpus) & (reqs.rid == a.rid)].itertuples())
    P = load_pools(O, a.corpus, a.variant)
    rec = P[a.rid]
    aspects = json.load(open(f'{O}/{a.aspects}'))
    asp = aspects.get(r.unit) or []
    pl = json.load(open(f'{O}/{a.platt}'))
    ctxs = load_contexts(O, a.corpus, corpus, aux, 'text')
    q = Req(r, rec, asp, pl, ctxs[r.report], page_of, nchar, aux, w0=0.0, gamma=a.gamma)
    K = a.k

    def dd(lst):
        return [lst[i] for i in dedup_rank(range(len(lst)), [page_of[u] for u in lst], K)]

    hy = rec['hybrid']
    ce_rank = sorted(hy, key=lambda u: -rec['ce_title'].get(u, -1e9))
    df = pd.read_csv(f'{O}/{a.icer}')
    row = df[(df.rid == a.rid) & (df.method == a.method)].iloc[0]
    sets = {'BM25': rec['bm25'][:K], 'Hybrid+dedup': dd(hy), 'Hybrid+CE+dedup': dd(ce_rank), 'ICER': row.sel.split()}
    gold = gold_of(r)
    pool_pages = {}
    for j, u in enumerate(q.pool):
        pool_pages.setdefault(page_of[u], []).append(j)
    out = dict(rid=a.rid, report=r.report, standard_id=r.standard_id, title=r.title, n_gold=len(gold),
               aspects=[dict(i=i + 1, aspect=x['aspect'], w=round(float(q.w[i]), 3), terms=x.get('terms', [])[:6],
                             cov_icer=float(c)) for i, (x, c) in enumerate(zip(asp, map(float, str(row.acov).split())))],
               sets={n: sorted({int(page_of[u]) for u in s}) for n, s in sets.items()}, runs=[])
    for run in runs(gold):
        js = [j for p in run for j in pool_pages.get(p, [])]
        best = None
        if js and len(asp):
            sub = q.R[:, js]
            ai, cj = np.unravel_index(np.argmax(sub), sub.shape)
            best = dict(aspect=int(ai + 1), r=round(float(sub[ai, cj]), 3), page=int(page_of[q.pool[js[cj]]]))
        out['runs'].append(dict(pages=[int(p) for p in run], in_pool=len(js), best=best,
                                reached={n: bool(set(out['sets'][n]) & set(run)) for n in sets}))
    if a.queries:
        Q = json.load(open(f'{O}/{a.queries}'))
        out['queries'] = Q.get(a.rid, [])
    js = json.dumps(out, indent=1, ensure_ascii=False)
    print(js)
    if a.save:
        open(a.save, 'w').write(js)


if __name__ == '__main__':
    main()
