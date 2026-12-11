"""Corpus and requirement tables for the experiments.

corpus/{tune,test_gri,test_esrs}.parquet: one row per chunk (uid, report, page, text, n_char, is_index).
reqs.parquet: one row per evaluated requirement (split, rid, query_id, report, standard_id, title,
              gold pages, delta, topic, index_only, unit). The tuning split = dev + 8 training reports.
Usage: python -I scripts/data/prep_corpus.py DATA_DIR OUT_DIR
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import START_RE, load  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(f'{OUT}/corpus', exist_ok=True)
tune = set(pd.read_csv(f'{OUT}/tune_reports.csv').report)
idx = pd.read_csv(f'{OUT}/index_pages.csv')
idx = set(zip(idx.report, idx.page_index))
qm = pd.read_csv(f'{OUT}/query_map.csv', keep_default_na=False)
ev = pd.read_csv(f'{OUT}/eval_queries.csv')

parts = {'tune': [('dev', None), ('train', tune)], 'test_gri': [('test_gri', None)], 'test_esrs': [('test_esrs', None)]}
for name, srcs in parts.items():
    dfs = []
    for sp, keep in srcs:
        d = load(D, 'documents', sp)
        if keep is not None:
            d = d[d.report_name.isin(keep)]
        dfs.append(d)
    d = pd.concat(dfs, ignore_index=True)
    d = d.rename(columns={'report_name': 'report', 'chunk_page_index': 'page'})
    d['page'] = d.page.astype(int)
    d['text'] = d.chunk_text.fillna('').map(lambda t: START_RE.sub(' ', t)).str.strip()
    d['n_char'] = d.text.str.len()
    d['is_index'] = [(r, p) in idx for r, p in zip(d.report, d.page)]
    d = d.sort_values(['report', 'page']).reset_index(drop=True)
    d['uid'] = [f'{name}:{i}' for i in range(len(d))]
    d[['uid', 'report', 'page', 'text', 'n_char', 'is_index']].to_parquet(f'{OUT}/corpus/{name}.parquet', index=False)
    print(name, len(d), 'chunks,', d.report.nunique(), 'reports,', int(d.is_index.sum()), 'index chunks')

ev = ev[ev.split.isin(['dev', 'test_gri', 'test_esrs']) | ((ev.split == 'train') & ev.report.isin(tune))].copy()
ev['corpus'] = ev.split.map({'dev': 'tune', 'train': 'tune', 'test_gri': 'test_gri', 'test_esrs': 'test_esrs'})
ev = ev.merge(qm[['query_id', 'title', 'std_key', 'topic', 'unit']].rename(columns={'topic': 'mtopic'}),
              on='query_id', how='left')
ev['rid'] = [f'r{i}' for i in range(len(ev))]
ev = ev[['rid', 'corpus', 'split', 'query_id', 'report', 'standard_id', 'title', 'std_key', 'mtopic', 'unit', 'gold_pages',
         'n_gold', 'delta', 'topic', 'index_only']]
ev.to_parquet(f'{OUT}/reqs.parquet', index=False)
print(ev.groupby('corpus').agg(n=('rid', 'size'), index_only=('index_only', 'sum'), dispersed=('delta', lambda s: (s >= 2).sum())))
