"""Dense-retriever baselines: rank the chunks of each report for the requirement title.

Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/baselines/dense_rank.py OUT --name gte --model Alibaba-NLP/gte-large-en-v1.5 --pooling cls
       [--query-prefix 'Instruct: ...\\nQuery: '] [--append-eos '<|endoftext|>'] [--dtype fp16|bf16] [--trust]
       [--corpora tune,test_gri,test_esrs]
Writes OUT/rank/{corpus}_{name}.pkl: rid -> top-100 uids (content-index pages removed).
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Dense  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--name', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--pooling', default='cls')
    ap.add_argument('--query-prefix', default='')
    ap.add_argument('--dtype', default='fp16')
    ap.add_argument('--trust', action='store_true')
    ap.add_argument('--max-len', type=int, default=1024)
    ap.add_argument('--append-eos', default='', help="token appended to every text, e.g. '<|endoftext|>' for Qwen3-Embedding")
    ap.add_argument('--batch-tokens', type=int, default=16384)
    ap.add_argument('--corpora', default='tune,test_gri,test_esrs')
    a = ap.parse_args()
    O = a.out
    enc = Dense(a.model, max_len=a.max_len, pooling=a.pooling, dtype=torch.bfloat16 if a.dtype == 'bf16' else torch.float16,
                trust_remote_code=a.trust, append_eos=a.append_eos)
    qp = a.query_prefix.replace('\\n', '\n')
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    os.makedirs(f'{O}/rank', exist_ok=True)
    for cn in a.corpora.split(','):
        t0 = time.time()
        c = pd.read_parquet(f'{O}/corpus/{cn}.parquet')
        path = f'{O}/emb/{cn}_{a.name}.npy'
        if os.path.exists(path):
            E = np.load(path)
        else:
            E = enc.encode(c.text.tolist(), batch_tokens=a.batch_tokens)
            np.save(path, E)
        rq = reqs[reqs.corpus == cn]
        Q = enc.encode([(r.title or str(r.standard_id)) for r in rq.itertuples()], prefix=qp)
        out = {}
        for rep, g in c.groupby('report'):
            keep = g[~g.is_index]
            Er = E[keep.index.to_numpy()].astype(np.float32)
            uids = keep.uid.to_numpy()
            for j in np.where((rq.report == rep).to_numpy())[0]:
                r = rq.iloc[j]
                # index-only requirements are ranked over all chunks of the report
                if r.index_only:
                    Ea, ua = E[g.index.to_numpy()].astype(np.float32), g.uid.to_numpy()
                    s = Ea @ Q[j].astype(np.float32)
                    out[r.rid] = list(ua[np.argsort(-s)[:100]])
                else:
                    s = Er @ Q[j].astype(np.float32)
                    out[r.rid] = list(uids[np.argsort(-s)[:100]])
        pickle.dump(out, open(f'{O}/rank/{cn}_{a.name}.pkl', 'wb'))
        print(cn, len(out), 'reqs', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
