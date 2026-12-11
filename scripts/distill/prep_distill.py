"""Training data for ICER-D: the cross-encoder distilled from the LLM's aspect judgments on the training reports.

The 50 training reports outside the tuning split (prep_train.py) are never used for tuning or testing. Their
requirements are mapped to standard text (map_queries.py --train-rest) and decomposed into the aspects of the other
splits (the units are shared; requirements whose unit has no aspects keep their title only).

  prep:  python -I scripts/distill/prep_distill.py prep SRC_OUT DST_OUT --aspects aspects_qwen35_std_s0.json
         writes DST_OUT/reqs.parquet (corpus train_rest, rids d0, d1, ...), DST_OUT/corpus/train_rest.parquet,
         DST_OUT/<aspects> and DST_OUT/extra_gold.pkl ({rid: the chunks on the gold pages}, judged as well, so that
         every requirement has candidates from its gold pages). Then score_pools.py --no-ce builds the candidate
         pools and llm_relevance.py judges them.
  pairs: python -I scripts/distill/prep_distill.py pairs DST_OUT --aspects aspects_qwen35_std_s0.json [--om 0.5] [--val-reports 5]
         [--neg-ratio 3] [--seed 0]
         writes DST_OUT/distill_pairs.parquet: rid, report, uid, j (-1: title, else aspect), query, y_llm
         (p_yes + om * p_part), y_page (chunk on a gold page), val (held-out report). Pairs with y_llm >= 0.1 are
         all kept; the others are sampled to neg_ratio per kept pair and requirement, with weight w = 1 / rate.
"""
import argparse
import glob
import json
import os
import pickle
import shutil

import numpy as np
import pandas as pd


def aspect_query(a):  # same as score_pools.aspect_query
    return (a['aspect'] + ' ' + ' '.join(a.get('terms', [])[:6])).strip()


def prep(a):
    S, D = a.src, a.dst
    os.makedirs(f'{D}/corpus', exist_ok=True)
    ev = pd.read_csv(f'{S}/eval_queries.csv')
    tune = set(pd.read_csv(f'{S}/tune_reports.csv').report)
    ev = ev[(ev.split == 'train') & ~ev.report.isin(tune) & ~ev.index_only].copy()
    qm = pd.read_csv(f'{S}/query_map_train_rest.csv', keep_default_na=False)
    ev = ev.merge(qm[['query_id', 'title', 'std_key', 'topic', 'unit']].rename(columns={'topic': 'mtopic'}),
                  on='query_id', how='left')
    ev['corpus'] = 'train_rest'
    ev['rid'] = [f'd{i}' for i in range(len(ev))]
    ev = ev[['rid', 'corpus', 'split', 'query_id', 'report', 'standard_id', 'title', 'std_key', 'mtopic', 'unit',
             'gold_pages', 'n_gold', 'delta', 'topic', 'index_only']]
    ev.to_parquet(f'{D}/reqs.parquet', index=False)
    shutil.copy(f'{S}/corpus/train_rest.parquet', f'{D}/corpus/train_rest.parquet')
    shutil.copy(f'{S}/{a.aspects}', f'{D}/{a.aspects}')
    c = pd.read_parquet(f'{D}/corpus/train_rest.parquet')
    c = c[~c.is_index]
    by = {k: g for k, g in c.groupby('report')}
    A = json.load(open(f'{D}/{a.aspects}'))
    extra = {}
    for r in ev.itertuples():
        gold = set(map(int, str(r.gold_pages).split()))
        g = by.get(r.report)
        extra[r.rid] = [] if g is None else g[g.page.isin(gold)].uid.tolist()
    pickle.dump(extra, open(f'{D}/extra_gold.pkl', 'wb'))
    has = ev.unit.map(lambda u: bool(A.get(u)))
    print(len(ev), 'requirements,', ev.report.nunique(), 'reports,', f'{has.mean():.1%} with aspects,',
          sum(map(len, extra.values())), 'gold-page chunks')


def pairs(a):
    D = a.dst
    reqs = pd.read_parquet(f'{D}/reqs.parquet').set_index('rid')
    A = json.load(open(f'{D}/{a.aspects}'))
    c = pd.read_parquet(f'{D}/corpus/train_rest.parquet')
    page_of = dict(zip(c.uid, c.page))
    L = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{D}/llmrel/train_rest*.parquet'))])
    L = L.drop_duplicates(['rid', 'uid', 'j']).dropna(subset=['p_yes'])
    L = L[L.rid.isin(reqs.index)]
    rng = np.random.default_rng(a.seed)
    reps = sorted(reqs.report.unique())
    val = set(rng.choice(reps, a.val_reports, replace=False))
    rows = []
    for rid, g in L.groupby('rid', sort=False):
        r = reqs.loc[rid]
        asp = A.get(r.unit) or []
        title = r.title or str(r.standard_id)
        gold = set(map(int, str(r.gold_pages).split()))
        for x in g.itertuples():
            if x.j >= len(asp):
                continue
            rows.append((rid, r.report, x.uid, int(x.j), title if x.j < 0 else aspect_query(asp[x.j]),
                         float(x.p_yes + a.om * x.p_part), float(page_of[x.uid] in gold)))
    df = pd.DataFrame(rows, columns=['rid', 'report', 'uid', 'j', 'query', 'y_llm', 'y_page'])
    df['val'] = df.report.isin(val)
    pos = df.y_llm >= 0.1
    keep = pos.copy()
    df['w'] = 1.0
    n_pos = df[pos].groupby('rid').size()
    for rid, idx in df[~pos].groupby('rid').groups.items():  # negatives: neg_ratio per kept pair of the requirement
        idx = np.asarray(idx)
        want = max(a.neg_min, a.neg_ratio * int(n_pos.get(rid, 0)))
        if want >= len(idx):
            keep.loc[idx] = True
            continue
        take = rng.choice(idx, want, replace=False)
        keep.loc[take] = True
        df.loc[take, 'w'] = len(idx) / want
    out = df[keep | df.val].reset_index(drop=True)  # the held-out reports keep every pair (validation)
    out.loc[out.val, 'w'] = 1.0
    out.to_parquet(f'{D}/distill_pairs.parquet', index=False)
    tr = out[~out.val]
    print(f'{len(df)} judged pairs of {df.rid.nunique()} requirements; kept {len(tr)} training pairs '
          f'({(tr.y_llm >= 0.1).mean():.1%} with y_llm >= 0.1, {tr.y_page.mean():.1%} on gold pages) and '
          f'{int(out.val.sum())} validation pairs of {len(val)} reports')
    print('validation reports:', sorted(val))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'pairs'])
    ap.add_argument('src', help='prep: SRC_OUT (eval_queries.csv, tune_reports.csv, query_map_train_rest.csv, '
                    'corpus/train_rest.parquet, aspects); pairs: DST_OUT')
    ap.add_argument('dst', nargs='?', default='')
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--om', type=float, default=0.5)
    ap.add_argument('--val-reports', type=int, default=5)
    ap.add_argument('--neg-ratio', type=int, default=3)
    ap.add_argument('--neg-min', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'prep':
        prep(a)
    else:
        a.dst = a.src
        pairs(a)


if __name__ == '__main__':
    main()
