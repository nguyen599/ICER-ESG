"""Page pairs for the verified evaluation of ESG-CID (Section 6.5): every (requirement, page) pair of the report of
each evaluated test requirement, flagged with the methods whose top-k page set contains the page, the gold pages of
the content index and their neighbours, and a judging priority.

Priority 0: pooled pairs (a page selected by some method, a gold page or a neighbour of one); 1: the other pages of
the requirements in --sample (the labelled sample, judged exhaustively); 2: the other pages of the other requirements.

Usage: python -I scripts/verification/verify_pool.py OUT --corpus test_gri --sel NAME=KIND:PATH[:KEY] [--sel ...] [--sample rids.csv]
       [--k 10] [--neighbours 1]
KIND is csv (run_select output with a sel column; KEY: method), selpkl (run_select --dump-sel pickle; KEY: method),
rank (pickle {rid: [uid, ...]} of a ranking, deduplicated by page to k pages) or poollist (prefix of the pool shards
{PATH}.N.pkl of score_pools.py; KEY: a ranked list in each record, e.g. bm25, deduplicated by page to k pages).
'{corpus}' in PATH is replaced by --corpus. Requirements are evaluated when they map to a standard text, are not
index-only and every method has a selection for them. Writes OUT/verify/{corpus}_pairs.parquet.
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd


def dedup_rank(order, page, k):
    out, seen = [], set()
    for u in order:
        if page.get(u) is not None and page[u] not in seen:
            out.append(u)
            seen.add(page[u])
        if len(out) == k:
            break
    return out


def load_sel(spec, corpus, page, k):
    """{rid: set of pages} of one method."""
    kind, rest = spec.split(':', 1)
    path, key = (rest.rsplit(':', 1) + [''])[:2] if kind != 'rank' else (rest, '')
    path = path.replace('{corpus}', corpus)
    if kind == 'csv':
        d = pd.read_csv(path, usecols=['rid', 'method', 'sel'])
        d = d[d.method == key].drop_duplicates('rid').dropna(subset=['sel'])
        return {r: {page[u] for u in s.split()} for r, s in zip(d.rid, d.sel)}
    if kind == 'selpkl':
        S = pickle.load(open(path, 'rb'))
        return {r: {page[u] for u in v[key]['sel']} for r, v in S.items() if key in v}
    if kind == 'rank':
        R = pickle.load(open(path, 'rb'))
        return {r: {page[u] for u in dedup_rank(o, page, k)} for r, o in R.items()}
    if kind == 'poollist':
        out = {}
        for f in sorted(glob.glob(f'{path}.*.pkl')):
            for r, rec in pickle.load(open(f, 'rb')).items():
                out[r] = {page[u] for u in dedup_rank(rec[key], page, k)}
        return out
    raise SystemExit(f'unknown kind {kind}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--sel', action='append', required=True, metavar='NAME=KIND:PATH[:KEY]')
    ap.add_argument('--sample', default='', help='CSV with a rid column: the labelled sample (priority 1)')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--neighbours', type=int, default=1)
    a = ap.parse_args()
    corp = pd.read_parquet(f'{a.out}/corpus/{a.corpus}.parquet', columns=['uid', 'report', 'page'])
    page = dict(zip(corp.uid, corp.page))
    pages_of = corp.groupby('report').page.apply(lambda s: sorted(set(s))).to_dict()
    reqs = pd.read_parquet(f'{a.out}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only & (reqs.std_key != '')]
    sels = {}
    for s in a.sel:
        name, spec = s.split('=', 1)
        sels[name] = load_sel(spec, a.corpus, page, a.k)
        print(f'{name}: {len(sels[name])} requirements, {np.mean([len(v) for v in sels[name].values()]):.2f} pages')
    ok = set.intersection(*[set(v) for v in sels.values()])
    dropped = len(reqs) - reqs.rid.isin(ok).sum()
    reqs = reqs[reqs.rid.isin(ok)]
    sample = set(pd.read_csv(a.sample).rid) if a.sample else set()
    rows = []
    for r in reqs.itertuples():
        gold = set(map(int, str(r.gold_pages).split()))
        allp = pages_of[r.report]
        lo, hi = allp[0], allp[-1]
        nb = {p + d for p in gold for d in range(-a.neighbours, a.neighbours + 1) if d} - gold
        nb = {p for p in nb if lo <= p <= hi}
        flags = {n: v[r.rid] for n, v in sels.items()}
        for p in sorted(set(allp) | gold | nb):
            f = {f'in_{n}': p in v for n, v in flags.items()}
            pooled = p in gold or p in nb or any(f.values())
            rows.append(dict(rid=r.rid, report=r.report, page=int(p), gold=p in gold, nb=p in nb, has_text=p in set(allp),
                             sample=r.rid in sample, prio=0 if pooled else 1 if r.rid in sample else 2, **f))
    P = pd.DataFrame(rows)
    os.makedirs(f'{a.out}/verify', exist_ok=True)
    P.to_parquet(f'{a.out}/verify/{a.corpus}_pairs.parquet', index=False)
    print(f'{a.corpus}: {P.rid.nunique()} requirements ({dropped} without every selection), {len(P)} pairs; '
          f'priority 0/1/2: {(P.prio == 0).sum()}/{(P.prio == 1).sum()}/{(P.prio == 2).sum()}; '
          f'{int(P.gold.sum())} gold pairs ({int((P.gold & ~P.has_text).sum())} without text); '
          f'{len(sample & set(P.rid))} sampled requirements')


if __name__ == '__main__':
    main()
