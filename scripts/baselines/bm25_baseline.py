"""BM25 baseline on the cleaned ESG-CID corpus (content-index pages removed), page-level set metrics.

Usage: python -I scripts/baselines/bm25_baseline.py DATA_DIR OUT_DIR   (needs OUT_DIR/eval_queries.csv and index_pages.csv)
Query = requirement title (ESG-CID protocol; the ID is used only if the title is empty).
"""
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')  # bm25s imports jax when installed; keep it off the GPU
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import bm25s
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import START_RE, load, load_queries, runs  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
K, POOL, CUT = 10, 50, 50
_ps = PorterStemmer()


def stem(words):
    return [_ps.stem(w) for w in words]

ev = pd.read_csv(f'{OUT}/eval_queries.csv')
ev = ev[~ev.index_only]
idx_pages = pd.read_csv(f'{OUT}/index_pages.csv')
idx = set(zip(idx_pages.report, idx_pages.page_index))


def metrics(pages_ranked_chunks, gold, k=K):
    """pages_ranked_chunks: page of each chunk in rank order."""
    top = pages_ranked_chunks[:k]
    sel = set(top)
    R = runs(gold)
    page_rank = list(dict.fromkeys(pages_ranked_chunks))[:CUT]
    rel = [p in gold for p in page_rank]
    first = next((i for i, r in enumerate(rel) if r), None)
    dcg = sum(1 / np.log2(i + 2) for i, r in enumerate(rel) if r)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gold), CUT)))
    return dict(pcov=len(sel & gold) / len(gold), segcov=np.mean([bool(set(r) & sel) for r in R]),
                complete=float(gold <= sel), red=1 - len(sel) / len(top), mrr=0 if first is None else 1 / (first + 1),
                ndcg=dcg / idcg)


rows, examples = [], {}
for sp in ['dev', 'test_gri', 'test_esrs']:
    docs = load(D, 'documents', sp)
    docs = docs[[(r, p) not in idx for r, p in zip(docs.report_name, docs.chunk_page_index)]].copy()
    docs['text'] = docs.chunk_text.fillna('').map(lambda t: START_RE.sub(' ', t))
    qs = load_queries(D, sp).set_index('query_id')
    e = ev[ev.split == sp]
    for rep, g in docs.groupby('report_name'):
        g = g.reset_index(drop=True)
        retr = bm25s.BM25()
        retr.index(bm25s.tokenize(g.text.tolist(), stopwords='en', stemmer=stem, show_progress=False), show_progress=False)
        er = e[e.report == rep]
        if er.empty:
            continue
        texts = [qs.loc[q, 'query_text'] or qs.loc[q, 'standard_id'] for q in er.query_id]
        res, _ = retr.retrieve(bm25s.tokenize(texts, stopwords='en', stemmer=stem, show_progress=False),
                               k=len(g), show_progress=False)
        for qrow, order in zip(er.itertuples(), res):
            gold = set(map(int, str(qrow.gold_pages).split()))
            pages = [int(g.chunk_page_index[i]) for i in order]
            dedup = list(dict.fromkeys(pages))
            m = metrics(pages, gold)
            md = metrics(dedup, gold)
            rows.append(dict(split=sp, query_id=qrow.query_id, topic=qrow.topic, delta=qrow.delta, n_gold=qrow.n_gold,
                             **m, **{f'{k}_dedup': v for k, v in md.items()},
                             pool50=len(set(pages[:POOL]) & gold) / len(gold)))
            if 'HYUNDAI_2024' in qrow.query_id and qrow.standard_id.endswith('BP-2'):
                examples[qrow.query_id] = dict(gold=sorted(gold), top10_pages=pages[:10], top10_dedup=dedup[:10])

df = pd.DataFrame(rows)
df.to_csv(f'{OUT}/bm25_perquery.csv', index=False)
df['dbin'] = df.delta.clip(upper=4)
cols = ['pcov', 'segcov', 'complete', 'red', 'pcov_dedup', 'segcov_dedup', 'complete_dedup', 'pool50', 'mrr', 'ndcg']
print(df.groupby('split')[cols].mean().round(3).to_string())
print(df[df.delta >= 2].groupby('split')[cols].mean().round(3).to_string())
by = df.groupby(['split', 'dbin'])[cols + ['n_gold']].mean().round(3)
by['n'] = df.groupby(['split', 'dbin']).size()
print(by.to_string())
by.reset_index().to_csv(f'{OUT}/bm25_by_delta.csv', index=False)
for k, v in examples.items():
    print(k, v)
