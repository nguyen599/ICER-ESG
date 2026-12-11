"""Online latency per requirement on one GPU (cost table), one requirement at a time with a warm GPU.

For a seeded sample of requirements, times the retrieval and scoring stages:
  bm25       title query, BM25 top 10
  dense      title query, BGE-M3 top K
  hybrid_ce  title query: BM25 and BGE-M3 top K, RRF, cross-encoder over the hybrid top K
  icer       title and aspect queries: BM25 and BGE-M3 top K each, RRF, pool of the top M per query,
             cross-encoder over (title, title list + pool) and (aspect, pool) for every aspect
Report indexes (BM25 index, chunk embeddings) are built once per report, offline, and are not timed.
Selection time is measured by run_select (column sel_ms). With --url, it also measures the single-request
prefill and decode speed of the LLM server (idle), from which LLM latency is estimated per call.
Output: OUT/results/cost_bench_{corpus}.csv (one row per requirement) and a printed summary.
Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/analysis/cost_bench.py OUT --corpus test_esrs --aspects aspects_qwen35_std_s0.json --n 50
       GeoRAG-style: --aspects aspects_qwen35_title_s0.json --unit-mode title --tag title (sub-queries of the title)
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Cross, Dense  # noqa: E402
from scripts.indexing.score_pools import Report, aspect_query, rrf  # noqa: E402


def llm_speed(url, model, n=3):
    """Prefill and decode speed of single requests to an idle server (tokens/s)."""
    from icer.llm_client import LLM
    llm = LLM(url, model)
    filler = ' '.join(['The company reports its greenhouse gas emissions for scopes one, two and three.'] * 300)
    pre, dec = [], []
    for i in range(n):
        p = f'[{i}] {filler}\nSummarize the text above in one word.'
        r = llm.chat(p, temperature=0.0, max_tokens=1)  # prefill-dominated
        pre.append(r['prompt_tokens'] / r['latency'])
        r = llm.chat(f'[{i}] Count from one to two hundred in words, separated by commas.', temperature=0.0, max_tokens=256)
        dec.append(r['completion_tokens'] / r['latency'])
    return float(np.median(pre)), float(np.median(dec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', default='test_esrs')
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--K', type=int, default=100)
    ap.add_argument('--M', type=int, default=30)
    ap.add_argument('--dense-model', default='BAAI/bge-m3')
    ap.add_argument('--cross-model', default='BAAI/bge-reranker-v2-m3')
    ap.add_argument('--emb-name', default='bge-m3')
    ap.add_argument('--url', default='')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--unit-mode', default='std', choices=['std', 'title'])
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    O = a.out
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    emb = np.load(f'{O}/emb/{a.corpus}_{a.emb_name}.npy')
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only].sort_values('rid')
    sample = reqs.sample(n=min(a.n, len(reqs)), random_state=a.seed)
    aspects = json.load(open(f'{O}/{a.aspects}'))
    dense, cross = Dense(a.dense_model), Cross(a.cross_model)
    reports = {}
    for rep in sample.report.unique():  # offline: per-report indexes
        ch = corpus[(corpus.report == rep) & ~corpus.is_index]
        reports[rep] = (Report(ch, emb), ch.text.to_numpy())

    def run(r):
        R, texts = reports[r.report]
        title = r.title or str(r.standard_id)
        unit = f'TITLE|{r.standard_id}|{r.title}' if a.unit_mode == 'title' else r.unit
        asp = aspects.get(unit) or []
        out = dict(rid=r.rid, m=len(asp))
        t = time.perf_counter()
        R.bm25([title], 10)
        out['bm25_s'] = time.perf_counter() - t
        t = time.perf_counter()  # dense retrieval alone (also the online cost of RAPTOR's collapsed-tree search)
        R.dense(dense.encode([title], prefix=''), a.K)
        out['dense_s'] = time.perf_counter() - t
        t = time.perf_counter()
        qv = dense.encode([title], prefix='')
        hy = rrf(R.bm25([title], a.K)[0], R.dense(qv, a.K)[0])[:a.K]
        cross.score([(title, texts[c]) for c in hy])
        out['hybrid_ce_s'] = time.perf_counter() - t
        out['hybrid_ce_pairs'] = len(hy)
        t = time.perf_counter()
        qs = [title] + [aspect_query(x) for x in asp]
        qv = dense.encode(qs, prefix='')
        hys = [rrf(b, d)[:a.K] for b, d in zip(R.bm25(qs, a.K), R.dense(qv, a.K))]
        pool = list(dict.fromkeys(c for h in hys for c in h[:a.M]))
        ttop = list(dict.fromkeys(hys[0] + pool))
        pairs = [(title, texts[c]) for c in ttop] + [(q, texts[c]) for q in qs[1:] for c in pool]
        cross.score(pairs)
        out['icer_s'] = time.perf_counter() - t
        out['icer_pairs'] = len(pairs)
        out['pool'] = len(pool)
        return out

    for r in list(sample.itertuples())[:3]:  # warm-up
        run(r)
    rows = [run(r) for r in sample.itertuples()]
    df = pd.DataFrame(rows)
    if a.url:
        pre, dec = llm_speed(a.url, a.model)
        df['llm_prefill_tps'], df['llm_decode_tps'] = pre, dec
    os.makedirs(f'{O}/results', exist_ok=True)
    df.to_csv(f'{O}/results/cost_bench_{a.corpus}{"_" + a.tag if a.tag else ""}.csv', index=False)
    print(df.drop(columns='rid').mean().round(4).to_string())


if __name__ == '__main__':
    main()
