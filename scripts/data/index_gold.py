"""Full gold pages (content-index pages kept) of the index-only requirements, for the separate evaluation.

Usage: python -I scripts/data/index_gold.py DATA_DIR OUT_DIR   ->  OUT_DIR/index_gold.csv (query_id, gold_pages, n_gold, delta)
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import SPLITS, load, runs  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
ev = pd.read_csv(f'{OUT}/eval_queries.csv')
need = set(ev.loc[ev.index_only, 'query_id'])
rows = []
for sp in SPLITS:
    docs, qr = load(D, 'documents', sp), load(D, 'qrels', sp)
    page = dict(zip(docs.chunk_id, docs.chunk_page_index.astype(int)))
    for q, g in qr[qr.query_id.isin(need)].groupby('query_id'):
        pages = sorted({page[c] for c in g.chunk_id})
        rows.append(dict(query_id=q, gold_pages=' '.join(map(str, pages)), n_gold=len(pages), delta=len(runs(pages))))
pd.DataFrame(rows).to_csv(f'{OUT}/index_gold.csv', index=False)
print(len(rows), 'index-only requirements of', len(need))
