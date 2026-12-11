"""Throughput and memory of ICER's cross-encoder scoring per report (Section S12): the (query, chunk) pairs that
score_pools.py scores for every requirement of a report (title x title list and pool, every aspect x pool), rebuilt
from the stored pools, scored as score_pools.py does (all pairs of a report in one call) on one GPU.

Usage: python -I scripts/analysis/ce_throughput.py OUT --corpus test_esrs --variant std_s0g --aspects aspects_qwen35_std_s0.json
       --model MODEL_DIR [--reports 0,1,2 | --shard i/n] [--batch-tokens 16384] [--per-req 0] [--out times.csv]
--per-req N also scores the first N requirements one at a time (the latency setting of Table 4).
Prints, per report, requirements, pairs, seconds, pairs/s, and the peak GPU memory allocated and reserved. Section S12
reports the throughput; the time per report is its pair count divided by the throughput.
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Cross  # noqa: E402


def aspect_query(x):
    return (x['aspect'] + ' ' + ' '.join(x.get('terms', [])[:6])).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--variant', default='std_s0g')
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--reports', default='')
    ap.add_argument('--shard', default='')
    ap.add_argument('--batch-tokens', type=int, default=16384)
    ap.add_argument('--per-req', type=int, default=0)
    ap.add_argument('--csv', default='')
    a = ap.parse_args()
    O = a.out  # noqa: E741
    aspects = json.load(open(f'{O}/{a.aspects}'))
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    text = dict(zip(corpus.uid, corpus.text))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only]
    P = {}
    for f in sorted(glob.glob(f'{O}/pools/{a.corpus}_{a.variant}.*.pkl')):
        P.update(pickle.load(open(f, 'rb')))
    reqs = reqs[reqs.rid.isin(P)]
    reps = sorted(reqs.report.unique())
    if a.reports:
        reps = [reps[int(i)] for i in a.reports.split(',')]
    elif a.shard:
        i, n = map(int, a.shard.split('/'))
        reps = reps[i::n]

    def pairs_of(r):
        rec = P[r.rid]
        add = set(rec.get('added') or [])
        pool = [u for u in rec['pool'] if u not in add]
        title = r.title or str(r.standard_id)
        asp = aspects.get(r.unit) or []
        ttop = list(dict.fromkeys(rec['hybrid'] + pool))  # the stored title list is already cut to K
        out = [(title, text[u]) for u in ttop]
        for x in asp[:rec['ce_asp'].shape[0]]:
            out += [(aspect_query(x), text[u]) for u in pool]
        return out

    cross = Cross(a.model, max_len=512)
    cross.score([('warm up', 'warm up')] * 64, batch_tokens=a.batch_tokens)
    torch.cuda.synchronize()
    rows = []
    if a.per_req:
        rq = reqs[reqs.report.isin(reps)].head(a.per_req)
        t = []
        for r in rq.itertuples():
            pr = pairs_of(r)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cross.score(pr, batch_tokens=a.batch_tokens)
            torch.cuda.synchronize()
            t.append((len(pr), time.perf_counter() - t0))
        t = np.array(t)
        print(f'one at a time: {len(t)} requirements, {t[:, 0].mean():.0f} pairs and {t[:, 1].mean():.2f} s per requirement '
              f'(median {np.median(t[:, 1]):.2f} s), {t[:, 0].sum() / t[:, 1].sum():.0f} pairs/s', flush=True)
    for rep in reps:
        rq = reqs[reqs.report == rep]
        allp = [p for r in rq.itertuples() for p in pairs_of(r)]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cross.score(allp, batch_tokens=a.batch_tokens)
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        row = dict(corpus=a.corpus, report=rep, reqs=len(rq), pairs=len(allp), seconds=el, pairs_per_s=len(allp) / el,
                   batch_tokens=a.batch_tokens, peak_alloc_gb=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_gb=torch.cuda.max_memory_reserved() / 2**30, gpu=torch.cuda.get_device_name())
        rows.append(row)
        print(f"{rep}: {row['reqs']} reqs, {row['pairs']} pairs, {el:.1f} s, {row['pairs_per_s']:.0f} pairs/s, "
              f"peak {row['peak_alloc_gb']:.2f} GB allocated, {row['peak_reserved_gb']:.2f} GB reserved", flush=True)
    if a.csv:
        pd.DataFrame(rows).to_csv(a.csv, index=False)


if __name__ == '__main__':
    main()
