"""Dense embeddings of every chunk of a corpus split (BGE-M3 CLS by default).
Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/indexing/embed_corpus.py OUT --corpus tune [--model BAAI/bge-m3 --tag bge-m3 --pooling cls]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Dense  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--corpus', required=True)
ap.add_argument('--model', default='BAAI/bge-m3')
ap.add_argument('--tag', default='bge-m3')
ap.add_argument('--pooling', default='cls')
ap.add_argument('--prefix', default='')
a = ap.parse_args()
c = pd.read_parquet(f'{a.out}/corpus/{a.corpus}.parquet')
t0 = time.time()
m = Dense(a.model, pooling=a.pooling)
e = m.encode(c.text.tolist(), prefix=a.prefix)
os.makedirs(f'{a.out}/emb', exist_ok=True)
np.save(f'{a.out}/emb/{a.corpus}_{a.tag}.npy', e)
print(a.corpus, e.shape, round(time.time() - t0), 's')
