"""Dense embeddings of every pool query (requirement title and aspect queries), for score_pools --query-emb.

Lets the pools of ICER-FT be built on another machine than the one that can run the dense model (gte-FT
needs a newer transformers). The queries are the ones score_pools builds: the title, then one query per
aspect (description + search terms).
Output: OUT/emb/{corpus}_{name}_queries.pkl, dict text -> float16 vector.
Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/indexing/embed_queries.py OUT --corpus test_gri --aspects aspects_qwen35_std_s0.json
       --model out/models/gte-ft --name gte-ft [--pooling cls] [--trust] [--unit-mode std|title]
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Dense  # noqa: E402


def aspect_query(a):  # same as score_pools.aspect_query
    return (a['aspect'] + ' ' + ' '.join(a.get('terms', [])[:6])).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--pooling', default='cls')
    ap.add_argument('--prefix', default='')
    ap.add_argument('--trust', action='store_true')
    ap.add_argument('--dtype', default='fp16')
    ap.add_argument('--unit-mode', default='std', choices=['std', 'title'])
    a = ap.parse_args()
    O = a.out
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only]
    aspects = json.load(open(f'{O}/{a.aspects}'))
    texts = []
    for r in reqs.itertuples():
        title = r.title or str(r.standard_id)
        unit = f'TITLE|{r.standard_id}|{r.title}' if a.unit_mode == 'title' else r.unit
        texts += [title] + [aspect_query(x) for x in aspects.get(unit) or []]
    texts = list(dict.fromkeys(texts))
    enc = Dense(a.model, pooling=a.pooling, dtype=torch.bfloat16 if a.dtype == 'bf16' else torch.float16,
                trust_remote_code=a.trust)
    E = enc.encode(texts, prefix=a.prefix.replace('\\n', '\n'))
    os.makedirs(f'{O}/emb', exist_ok=True)
    pickle.dump(dict(zip(texts, E.astype(np.float16))), open(f'{O}/emb/{a.corpus}_{a.name}_queries.pkl', 'wb'))
    print(a.corpus, len(texts), 'queries', flush=True)


if __name__ == '__main__':
    main()
