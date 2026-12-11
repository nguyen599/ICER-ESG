"""BGE-M3 embeddings of section titles and aspect descriptions (for the section-affinity prior).

Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/indexing/embed_aux.py OUT --aspects a.json,b.json [--model PATH]
Writes OUT/emb/aux_bge-m3.pkl: dict text -> float32 vector (unit norm).
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Dense  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--aspects', default='')
    ap.add_argument('--model', default='BAAI/bge-m3')
    a = ap.parse_args()
    texts = set()
    for f in glob.glob(f'{a.out}/sections/*_pages.parquet'):
        texts |= set(pd.read_parquet(f).section) - {''}
    files = a.aspects.split(',') if a.aspects else [os.path.basename(f) for f in glob.glob(f'{a.out}/aspects_*.json')]
    for fn in files:
        for lst in json.load(open(f'{a.out}/{fn}')).values():
            texts |= {x['aspect'] for x in lst}
    rq = pd.read_parquet(f'{a.out}/reqs.parquet')
    texts |= {(t or str(s)) for t, s in zip(rq.title, rq.standard_id)}
    path = f'{a.out}/emb/aux_bge-m3.pkl'
    have = pickle.load(open(path, 'rb')) if os.path.exists(path) else {}
    todo = sorted(texts - set(have))
    if todo:
        v = Dense(a.model).encode(todo, prefix='')
        have.update({t: np.asarray(x, dtype=np.float32) for t, x in zip(todo, v)})
    os.makedirs(f'{a.out}/emb', exist_ok=True)
    pickle.dump(have, open(path, 'wb'))
    print('aux embeddings', len(have), 'new', len(todo))


if __name__ == '__main__':
    main()
