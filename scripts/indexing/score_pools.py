"""Candidate pools and relevance scores (Section 4.3), cached for every selection variant.

For each requirement: title query and one query per aspect (description + search terms); BM25 and
BGE-M3 rankings over the report's chunks (content-index pages removed), fused with RRF (k=60);
the top M of every query form the pool C0. The cross-encoder scores (title, c) for the title's
hybrid top 100 and the pool, and (aspect, c) for every aspect and pool chunk.
Output: OUT/pools/{corpus}_{variant}.{shard}.pkl, dict rid -> record.
Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/indexing/score_pools.py OUT --corpus tune --aspects aspects_qwen35_std.json
       --variant std [--shard 0 --nshards 2] [--M 30] [--keep-index]
       [--emb-name gte-ft --query-emb emb/{corpus}_gte-ft_queries.pkl]  (ICER-FT: dense side precomputed)
       [--add-gold]  (oracle-pool analysis: every chunk on a gold page that the pool misses is appended to the
                      pool and scored like the others; the record lists them under 'added', and
                      run_select.py --drop-added removes them again to reproduce the normal pool)
       [--no-ce]  (candidates only, no cross-encoder: the ICER-D training pools that the LLM judges; ce_title is
                   empty and ce_asp holds zeros)
"""
import argparse
import json
import os
import pickle
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')  # bm25s imports jax when installed; keep it off the GPU
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import bm25s
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Cross, Dense  # noqa: E402

try:
    from nltk.stem import PorterStemmer
    _ps = PorterStemmer()

    def stem(ws):
        return [_ps.stem(w) for w in ws]
except ImportError:  # pragma: no cover
    import Stemmer
    _st = Stemmer.Stemmer('porter')

    def stem(ws):
        return _st.stemWords(ws)


def tok(texts):
    return bm25s.tokenize(texts, stopwords='en', stemmer=stem, show_progress=False)


def rrf(*rankings, k=60):
    s = {}
    for rk in rankings:
        for i, c in enumerate(rk):
            s[c] = s.get(c, 0.0) + 1.0 / (k + i + 1)
    return [c for c, _ in sorted(s.items(), key=lambda x: -x[1])]


class Report:
    def __init__(self, chunks, emb):
        self.idx = chunks.index.to_numpy()
        self.uids = chunks.uid.to_numpy()
        self.emb = emb[self.idx].astype(np.float32)
        self.bm = bm25s.BM25()
        self.bm.index(tok(chunks.text.tolist()), show_progress=False)
        self.n = len(chunks)

    def bm25(self, qs, k):
        k = min(k, self.n)
        res, sc = self.bm.retrieve(tok(qs), k=k, show_progress=False)
        return [[int(i) for i in r] for r in res]

    def dense(self, qv, k):
        s = qv.astype(np.float32) @ self.emb.T
        return [list(np.argsort(-row)[:k]) for row in s]


def aspect_query(a):
    return (a['aspect'] + ' ' + ' '.join(a.get('terms', [])[:6])).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--shard-by', default='report', choices=['report', 'req'])
    ap.add_argument('--M', type=int, default=30)
    ap.add_argument('--K', type=int, default=100)
    ap.add_argument('--keep-index', action='store_true')
    ap.add_argument('--only-index-reqs', action='store_true')
    ap.add_argument('--unit-mode', default='std', choices=['std', 'title'])
    ap.add_argument('--dense-model', default='BAAI/bge-m3')
    ap.add_argument('--emb-name', default='bge-m3', help='chunk embeddings OUT/emb/{corpus}_{emb_name}.npy')
    ap.add_argument('--reuse-title', default='', help='variant whose cached title CE scores are reused')
    ap.add_argument('--cross-model', default='BAAI/bge-reranker-v2-m3')
    ap.add_argument('--query-emb', default='', help='precomputed query embeddings (embed_queries.py), relative to OUT')
    ap.add_argument('--add-gold', action='store_true', help='append the gold-page chunks missing from the pool (oracle pool)')
    ap.add_argument('--no-ce', action='store_true', help='candidate lists only (ICER-D training pools)')
    a = ap.parse_args()
    O = a.out
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    emb = np.load(f'{O}/emb/{a.corpus}_{a.emb_name}.npy')
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[reqs.corpus == a.corpus]
    reqs = reqs[reqs.index_only] if a.only_index_reqs else reqs[~reqs.index_only]
    if a.shard_by == 'req':
        reqs = reqs.sort_values('rid').iloc[a.shard::a.nshards]
        reps = sorted(reqs.report.unique())
    else:
        reps = sorted(reqs.report.unique())[a.shard::a.nshards]
        reqs = reqs[reqs.report.isin(reps)]
    aspects = json.load(open(f'{O}/{a.aspects}'))
    if a.query_emb:  # dense model run elsewhere: look the query vectors up instead of encoding them
        qemb = pickle.load(open(f'{O}/{a.query_emb}', 'rb'))
        dense = None
    else:
        dense = Dense(a.dense_model)
    cross = None if a.no_ce else Cross(a.cross_model)
    old_title = {}
    if a.reuse_title:
        import glob
        for f in glob.glob(f'{O}/pools/{a.corpus}_{a.reuse_title}.*.pkl'):
            old_title.update({k: v['ce_title'] for k, v in pickle.load(open(f, 'rb')).items()})
        print('reusing title scores of', len(old_title), 'requirements', flush=True)
    out, t0, npairs = {}, time.time(), 0
    for rep in reps:
        ch = corpus[(corpus.report == rep) & (a.keep_index | ~corpus.is_index)]
        if len(ch) == 0 or not ch.text.str.strip().str.len().sum():
            print(rep, 'has no text layer; skipped', flush=True)
            continue
        R = Report(ch, emb)
        rq = reqs[reqs.report == rep]
        texts = ch.text.to_numpy()
        pages = ch.page.to_numpy()
        todo, allpairs = [], []
        for r in rq.itertuples():  # build every pair of the report, then score them in one call
            title = r.title or str(r.standard_id)
            unit = f'TITLE|{r.standard_id}|{r.title}' if a.unit_mode == 'title' else r.unit
            asp = aspects.get(unit) or []
            qs = [title] + [aspect_query(x) for x in asp]
            qv = np.stack([qemb[q] for q in qs]) if dense is None else dense.encode(qs, prefix='')
            bm = R.bm25(qs, a.K)
            de = R.dense(qv, a.K)
            hy = [rrf(b, d)[:a.K] for b, d in zip(bm, de)]
            pool = list(dict.fromkeys(c for h in hy for c in h[:a.M]))
            added = []
            if a.add_gold:
                gold, inp = set(map(int, str(r.gold_pages).split())), set(pool)
                added = [c for c in range(len(texts)) if pages[c] in gold and c not in inp]
                pool += added
            ttop = list(dict.fromkeys(hy[0] + pool))
            known = old_title.get(r.rid, {})
            tnew = [] if a.no_ce else [c for c in ttop if R.uids[c] not in known]
            pairs = [(title, texts[c]) for c in tnew]
            for q in qs[1:]:
                pairs += [] if a.no_ce else [(q, texts[c]) for c in pool]
            todo.append((r, asp, qs, bm, de, hy, pool, ttop, tnew, known, added, len(allpairs), len(pairs)))
            allpairs += pairs
        sc = cross.score(allpairs) if allpairs else np.zeros(0, dtype=np.float32)
        npairs += len(allpairs)
        for r, asp, qs, bm, de, hy, pool, ttop, tnew, known, added, off, npr in todo:
            s = sc[off:off + npr]
            fresh = dict(zip((R.uids[c] for c in tnew), s[:len(tnew)].tolist()))
            if a.no_ce:
                ce_title, ce_asp = {}, np.zeros((len(qs) - 1, len(pool)))
            else:
                ce_title = {R.uids[c]: (fresh[R.uids[c]] if R.uids[c] in fresh else known[R.uids[c]]) for c in ttop}
                ce_asp = s[len(tnew):].reshape(len(qs) - 1, len(pool)) if len(qs) > 1 else np.zeros((0, len(pool)))
            out[r.rid] = dict(pool=[R.uids[c] for c in pool], bm25=[R.uids[c] for c in bm[0]], dense=[R.uids[c] for c in de[0]],
                              hybrid=[R.uids[c] for c in hy[0]], ce_title=ce_title, ce_asp=ce_asp.astype(np.float32),
                              asp_hybrid=[[R.uids[c] for c in h] for h in hy[1:]], n_aspects=len(asp))
            if a.add_gold:
                out[r.rid]['added'] = [R.uids[c] for c in added]
        el = time.time() - t0
        print(f'{rep}: {len(rq)} reqs, total {len(out)} reqs, {npairs} pairs, {npairs / el:.0f} pairs/s', flush=True)
    os.makedirs(f'{O}/pools', exist_ok=True)
    tag = '_idx' if a.only_index_reqs else ''
    pickle.dump(out, open(f'{O}/pools/{a.corpus}_{a.variant}{tag}.{a.shard}.pkl', 'wb'))
    print('done', len(out), 'reqs', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
