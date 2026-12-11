"""ESG-CID statistics after content-index removal (Table 1, Fig. 2a, per-topic dispersion, index-gold subset).

Usage: python -I scripts/data/esgcid_stats.py DATA_DIR OUT_DIR
Writes OUT_DIR/esgcid_split_stats.csv, delta_hist.csv, topic_dispersion.csv, eval_queries.csv, index_pages.csv
"""
import re
import sys

import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import SPLITS, load, load_queries, page_table, report_of, runs

D, OUT = sys.argv[1], sys.argv[2]


def topic(split, sid):
    sid = sid.strip()
    if split == 'test_esrs' or re.match(r'^(ESRS|E\d|S\d|G\d)', sid):
        m = re.match(r'^(ESRS 2|E\d|S\d|G\d)', sid.replace('ESRS E', 'E').replace('ESRS S', 'S').replace('ESRS G', 'G'))
        return m.group(1) if m else 'other'
    num = re.search(r'(\d{1,3})-\d', sid)
    if not num:
        return 'other'
    n = int(num.group(1))
    return {1: 'GRI 1', 2: 'GRI 2', 3: 'GRI 3'}.get(n, f'GRI {n // 100}00')


split_rows, hist_rows, eval_rows, topic_rows, idx_rows = [], [], [], [], []
for sp in SPLITS:
    docs, qs, qr = load(D, 'documents', sp), load_queries(D, sp), load(D, 'qrels', sp)
    pg = page_table(docs)
    idx = set(map(tuple, pg.loc[pg.is_index, ['report_name', 'chunk_page_index']].values))
    idx_rows += [dict(split=sp, report=r, page_index=int(p)) for r, p in sorted(idx)]
    key = dict(zip(docs.chunk_id, zip(docs.report_name, docs.chunk_page_index)))
    gold = qr.groupby('query_id')['chunk_id'].apply(lambda cs: {key[c] for c in cs})
    n_lab = n_idx_only = n_idx_part = 0
    for q in qs.itertuples():
        if q.query_id not in gold:
            continue
        n_lab += 1
        allp = gold[q.query_id]
        keep = {p for (r, p) in allp if (r, p) not in idx}
        dropped = len(allp) - len(keep)
        if not keep:
            n_idx_only += 1
        elif dropped:
            n_idx_part += 1
        eval_rows.append(dict(split=sp, query_id=q.query_id, standard_id=q.standard_id, report=report_of(q.query_id),
                              topic=topic(sp, q.standard_id), n_gold_raw=len(allp), n_gold=len(keep),
                              delta_raw=len(runs([p for _, p in allp])), delta=len(runs(keep)),
                              index_only=not keep, gold_pages=' '.join(map(str, sorted(keep)))))
    ev = pd.DataFrame([e for e in eval_rows if e['split'] == sp and not e['index_only']])
    split_rows.append(dict(split=sp, reports=docs.report_name.nunique(), chunks=len(docs), pages=len(pg),
                           pages_per_report=round(len(pg) / docs.report_name.nunique(), 1),
                           index_pages=len(idx), index_page_share=round(len(idx) / len(pg), 4),
                           queries=len(qs), dup_rows_merged=int((qs.n_rows - 1).sum()), entity_specific=int(qs.standard_id.str.startswith('Own').sum()), labelled=n_lab, index_only=n_idx_only, index_partial=n_idx_part,
                           evaluated=len(ev), gold_pages_mean=round(ev.n_gold.mean(), 2),
                           gold_pages_median=float(ev.n_gold.median()), delta_mean=round(ev.delta.mean(), 2),
                           delta_ge2=round((ev.delta >= 2).mean(), 4), delta_ge3=round((ev.delta >= 3).mean(), 4)))
    for d in [1, 2, 3, 4]:
        sel = ev.delta >= 4 if d == 4 else ev.delta == d
        hist_rows.append(dict(split=sp, delta=d, n=int(sel.sum()), share=round(sel.mean(), 4)))
    if sp.startswith('test'):
        for t, g in ev.groupby('topic'):
            topic_rows.append(dict(split=sp, topic=t, n=len(g), gold_pages_mean=round(g.n_gold.mean(), 2),
                                   delta_ge2=round((g.delta >= 2).mean(), 4)))

pd.DataFrame(split_rows).to_csv(f'{OUT}/esgcid_split_stats.csv', index=False)
pd.DataFrame(hist_rows).to_csv(f'{OUT}/delta_hist.csv', index=False)
pd.DataFrame(topic_rows).to_csv(f'{OUT}/topic_dispersion.csv', index=False)
pd.DataFrame(eval_rows).to_csv(f'{OUT}/eval_queries.csv', index=False)
pd.DataFrame(idx_rows).to_csv(f'{OUT}/index_pages.csv', index=False)
print(pd.DataFrame(split_rows).T.to_string())
print(pd.DataFrame(hist_rows).pivot(index='delta', columns='split', values='share').to_string())
print(pd.DataFrame(topic_rows).to_string())
ev = pd.DataFrame(eval_rows)
io = ev[ev.index_only]
print('index-only ids:', io.groupby('split').standard_id.apply(lambda s: ', '.join(sorted(set(s)))).to_dict())
h = ev[ev.query_id.str.contains('HYUNDAI_2024') & ev.standard_id.str.contains('BP-2')]
print(h[['query_id', 'n_gold_raw', 'n_gold', 'delta', 'gold_pages']].to_string())
