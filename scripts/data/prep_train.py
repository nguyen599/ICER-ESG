"""Training data for gte-FT / ICER-FT: the 50 training reports outside the tuning split.

Usage: python -I scripts/data/prep_train.py DATA_DIR OUT_DIR
Writes OUT/corpus/train_rest.parquet (chunks) and OUT/ft/train_rest_reqs.parquet (title, gold pages).
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import START_RE, load  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(f'{OUT}/ft', exist_ok=True)
tune = set(pd.read_csv(f'{OUT}/tune_reports.csv').report)
idx = pd.read_csv(f'{OUT}/index_pages.csv')
idx = set(zip(idx.report, idx.page_index))
d = load(D, 'documents', 'train')
d = d[~d.report_name.isin(tune)].rename(columns={'report_name': 'report', 'chunk_page_index': 'page'})
d['page'] = d.page.astype(int)
d['text'] = d.chunk_text.fillna('').map(lambda t: START_RE.sub(' ', t)).str.strip()
d['n_char'] = d.text.str.len()
d['is_index'] = [(r, p) in idx for r, p in zip(d.report, d.page)]
d = d.sort_values(['report', 'page']).reset_index(drop=True)
d['uid'] = [f'train_rest:{i}' for i in range(len(d))]
d[['uid', 'report', 'page', 'text', 'n_char', 'is_index']].to_parquet(f'{OUT}/corpus/train_rest.parquet', index=False)
ev = pd.read_csv(f'{OUT}/eval_queries.csv')
ev = ev[(ev.split == 'train') & ~ev.report.isin(tune) & ~ev.index_only]
qm = pd.read_csv(f'{OUT}/query_map.csv', keep_default_na=False)
ev = ev.merge(qm[['query_id', 'title']], on='query_id', how='left')
ev['title'] = [t if isinstance(t, str) and t else s for t, s in zip(ev.title, ev.standard_id)]
ev[['query_id', 'report', 'standard_id', 'title', 'gold_pages', 'n_gold', 'delta']].to_parquet(f'{OUT}/ft/train_rest_reqs.parquet', index=False)
print(len(d), 'chunks', d.report.nunique(), 'reports', len(ev), 'requirements')
