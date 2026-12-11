"""RAPTOR baseline (Sarthi et al., 2024) per report: recursive UMAP + GMM clustering of chunk embeddings
(global then local, BIC-selected number of clusters, soft threshold 0.1), LLM summaries of at most 100
tokens per cluster, up to 5 layers; collapsed-tree retrieval ranks all nodes by cosine similarity to the
requirement title. A selected summary node is replaced by its most similar descendant chunk that is not
yet selected, so that the evidence set consists of report chunks with pages.

Usage: CUDA_VISIBLE_DEVICES=1 python -I scripts/baselines/raptor.py OUT --corpora test_gri,test_esrs --url http://localhost:8000
       --model-path BGE_M3_PATH [--tok-file TOKENS.parquet]
       (writes OUT/raptor/{corpus}_tree.pkl and OUT/results/{corpus}_raptor.csv; with --tok-file, columns uid and ntok
       with the reader's token counts, also tokx_raptor filled by exact counts; every row stores its selection in sel)
"""
import argparse
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.modules.setdefault('tensorflow', None)  # umap's optional parametric module imports TensorFlow
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.core import fill_budget, set_metrics  # noqa: E402
from icer.llm_client import LLM  # noqa: E402

SUM_PROMPT = 'Write a summary of the following, including as many key details as possible: {context}:'


def umap_reduce(X, dim, n_neighbors):
    import umap
    n_neighbors = max(2, min(n_neighbors, len(X) - 1))
    return umap.UMAP(n_neighbors=n_neighbors, n_components=min(dim, len(X) - 2), metric='cosine', random_state=0).fit_transform(X)


def gmm_clusters(X, threshold=0.1, max_clusters=50, seed=0):
    from sklearn.mixture import GaussianMixture
    ns = range(1, min(max_clusters, len(X)) + 1)
    bics = [GaussianMixture(n_components=n, random_state=seed).fit(X).bic(X) for n in ns]
    n = ns[int(np.argmin(bics))]
    g = GaussianMixture(n_components=n, random_state=seed).fit(X)
    P = g.predict_proba(X)
    return [np.where(p > threshold)[0] for p in P], n


def cluster(E, dim=10, threshold=0.1):
    """Global then local clustering as in RAPTOR's perform_clustering; returns a list of index arrays."""
    n = len(E)
    if n <= dim + 1:
        return [np.arange(n)]
    Xg = umap_reduce(E, dim, int((n - 1) ** 0.5))
    lab, ng = gmm_clusters(Xg, threshold)
    out = []
    for i in range(ng):
        idx = np.array([j for j in range(n) if i in lab[j]])
        if len(idx) == 0:
            continue
        if len(idx) <= dim + 1:
            out.append(idx)
            continue
        Xl = umap_reduce(E[idx], dim, 10)
        ll, nl = gmm_clusters(Xl, threshold)
        for k in range(nl):
            sub = np.array([j for j in range(len(idx)) if k in ll[j]])
            if len(sub):
                out.append(idx[sub])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpora', default='test_gri,test_esrs')
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--model-path', default='BAAI/bge-m3')
    ap.add_argument('--layers', type=int, default=5)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--B', type=int, default=4096)
    ap.add_argument('--max-cluster-chars', type=int, default=14000)
    ap.add_argument('--tok-file', default='')
    a = ap.parse_args()
    from icer.encoders import Dense
    O = a.out
    llm = LLM(a.url, a.model)
    dense = Dense(a.model_path)
    os.makedirs(f'{O}/raptor', exist_ok=True)
    import pickle as pk
    aux = pk.load(open(f'{O}/emb/aux_bge-m3.pkl', 'rb'))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    for cn in a.corpora.split(','):
        c = pd.read_parquet(f'{O}/corpus/{cn}.parquet')
        emb = np.load(f'{O}/emb/{cn}_bge-m3.npy').astype(np.float32)
        tpath = f'{O}/raptor/{cn}_tree.pkl'
        if os.path.exists(tpath):
            trees = pickle.load(open(tpath, 'rb'))
        else:
            trees = {}
            for rep, g in c[~c.is_index].groupby('report'):  # level 0
                trees[rep] = dict(text=g.text.tolist(), emb=emb[g.index.to_numpy()], leaves=[[u] for u in g.uid], level=[0] * len(g))
            frontier = {rep: list(range(len(t['text']))) for rep, t in trees.items()}
            calls = ptok = ctok = 0
            for layer in range(1, a.layers + 1):
                jobs = []
                for rep, ids in frontier.items():
                    if len(ids) <= 11:
                        continue
                    t = trees[rep]
                    for cl in cluster(t['emb'][ids]):
                        nodes = [ids[j] for j in cl]
                        ctx = '\n\n'.join(t['text'][j] for j in nodes)[:a.max_cluster_chars]
                        jobs.append((rep, nodes, SUM_PROMPT.format(context=ctx)))
                if not jobs:
                    break
                with ThreadPoolExecutor(64) as ex:
                    res = list(ex.map(lambda j: llm.chat(j[2], temperature=0.0, max_tokens=100), jobs))
                texts = [r['text'].strip() or 'summary unavailable' for r in res]
                calls += len(res)
                ptok += sum(r['prompt_tokens'] for r in res)
                ctok += sum(r['completion_tokens'] for r in res)
                E = dense.encode(texts, prefix='').astype(np.float32)
                newf = {}
                for (rep, nodes, _), txt, e in zip(jobs, texts, E):
                    t = trees[rep]
                    t['text'].append(txt)
                    t['emb'] = np.vstack([t['emb'], e[None]])
                    t['leaves'].append(sorted({u for j in nodes for u in t['leaves'][j]}))
                    t['level'].append(layer)
                    newf.setdefault(rep, []).append(len(t['text']) - 1)
                frontier = newf
                print(cn, 'layer', layer, len(jobs), 'summaries', flush=True)
            trees['_cost'] = dict(calls=calls, ptok=ptok, ctok=ctok)
            pickle.dump(trees, open(tpath, 'wb'))
        page_of = dict(zip(c.uid, c.page))
        nchar = dict(zip(c.uid, c.n_char))
        ntok = {}
        if a.tok_file:
            tf = pd.read_parquet(a.tok_file)
            ntok = dict(zip(tf.uid, tf.ntok))
        pos = {u: i for i, u in enumerate(c.uid)}
        rows = []
        for r in reqs[(reqs.corpus == cn) & ~reqs.index_only].itertuples():
            t = trees[r.report]
            q = aux[r.title or str(r.standard_id)]
            s = t['emb'] @ q
            order = np.argsort(-s)
            sel, ranked = [], []
            for j in order:
                if t['level'][j] == 0:
                    u = t['leaves'][j][0]
                else:  # most similar descendant chunk not yet chosen
                    cand = [u for u in t['leaves'][j] if u not in ranked]
                    if not cand:
                        continue
                    u = max(cand, key=lambda x: float(emb[pos[x]] @ q))
                if u not in ranked:
                    ranked.append(u)
                if len(ranked) >= 100:
                    break
            gold = set(map(int, str(r.gold_pages).split()))
            base = dict(rid=r.rid, report=r.report, split=r.split, delta=r.delta, n_gold=r.n_gold, topic=r.topic)
            m = set_metrics([page_of[u] for u in ranked[:a.k]], [page_of[u] for u in ranked], gold, a.k)
            rows.append({**base, 'method': 'raptor', **m, 'sel': ' '.join(ranked[:a.k]), 'ranked': ' '.join(ranked)})
            for name, cnt in [('tok_raptor', {u: nchar[u] / 4.0 for u in ranked})] + ([('tokx_raptor', ntok)] if ntok else []):
                L = np.array([float(cnt[u]) for u in ranked])
                sel = [ranked[i] for i in fill_budget(range(len(ranked)), L, a.B)]
                ex = dict(tokens_c4=float(sum(nchar[u] for u in sel) / 4.0), sel=' '.join(sel))
                if ntok:
                    ex['tokens_exact'] = float(sum(ntok[u] for u in sel))
                rows.append({**base, 'method': name, **set_metrics([page_of[u] for u in sel], None, gold, len(sel)), **ex})
        df = pd.DataFrame(rows)
        os.makedirs(f'{O}/results', exist_ok=True)
        df.to_csv(f'{O}/results/{cn}_raptor.csv', index=False)
        print(cn, df.groupby('method')[['pcov', 'segcov', 'complete', 'red']].mean().round(3).to_string(), trees.get('_cost'), flush=True)


if __name__ == '__main__':
    main()
