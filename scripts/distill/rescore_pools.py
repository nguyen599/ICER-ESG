"""Rescore cached candidate pools with another cross-encoder (ICER-D, Section 6.7), keeping every candidate.

The pools of score_pools.py (OUT/pools/{corpus}_{src}.{shard}.pkl) keep their candidates, rankings and added gold
chunks; only the cross-encoder scores are recomputed: ce_title for every chunk that has one and ce_asp for every pair
of aspect and pool chunk, with the queries of score_pools.py (the title, and each aspect's description with its first
six search terms). The comparison with the source variant therefore changes the relevance model and nothing else.

Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/distill/rescore_pools.py OUT --corpus tune --src std_s0g --dst std_s0d
       --cross-model DIR --aspects aspects_qwen35_std_s0.json [--shards 0,1]
Writes OUT/pools/{corpus}_{dst}.{shard}.pkl for the given source shards (default: all).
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Cross  # noqa: E402


def aspect_query(a):  # same as score_pools.aspect_query
    return (a['aspect'] + ' ' + ' '.join(a.get('terms', [])[:6])).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--cross-model', required=True)
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--shards', default='')
    a = ap.parse_args()
    od = a.out
    reqs = pd.read_parquet(f'{od}/reqs.parquet').set_index('rid')
    A = json.load(open(f'{od}/{a.aspects}'))
    c = pd.read_parquet(f'{od}/corpus/{a.corpus}.parquet')
    text = dict(zip(c.uid, c.text))
    files = sorted(glob.glob(f'{od}/pools/{a.corpus}_{a.src}.*.pkl'))
    if a.shards:
        keep = {int(x) for x in a.shards.split(',')}
        files = [f for f in files if int(f.rsplit('.', 2)[1]) in keep]
    cross = Cross(a.cross_model)
    for f in files:
        t0 = time.time()
        P = pickle.load(open(f, 'rb'))
        out, n_pairs = {}, 0
        for rid, rec in P.items():
            r = reqs.loc[rid]
            title = r.title or str(r.standard_id)
            asp = A.get(r.unit) or []
            m = rec['ce_asp'].shape[0]
            assert m == len(asp) or m == 0, (rid, m, len(asp))
            tu = list(rec['ce_title'])
            pairs = [(title, text[u]) for u in tu]
            pairs += [(aspect_query(asp[j]), text[u]) for j in range(m) for u in rec['pool']]
            s = cross.score(pairs) if pairs else np.zeros(0, dtype=np.float32)
            n_pairs += len(pairs)
            new = dict(rec)
            new['ce_title'] = {u: float(x) for u, x in zip(tu, s[:len(tu)])}
            new['ce_asp'] = s[len(tu):].reshape(m, len(rec['pool'])).astype(np.float32) if m else rec['ce_asp']
            out[rid] = new
        dst = f.replace(f'{a.corpus}_{a.src}.', f'{a.corpus}_{a.dst}.')
        pickle.dump(out, open(dst + '.tmp', 'wb'))
        os.replace(dst + '.tmp', dst)
        print(f'{os.path.basename(dst)}: {len(out)} requirements, {n_pairs} pairs in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
