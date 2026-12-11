"""Fine-tune gte-large-en-v1.5 with a multi-positive contrastive loss (gte-FT; dense retriever of ICER-FT).

Each step takes Bq requirements; for each, P chunks on gold pages and H hard negatives (top-ranked
non-gold chunks of the same report under the base model). The loss for query i is
-log( sum_{p in Pos(i)} e^{s_ip/t} / sum_j e^{s_ij/t} ) over all passages of the batch, where Pos(i)
contains every in-batch chunk on a gold page of i.
Usage: CUDA_VISIBLE_DEVICES=0 python -I scripts/baselines/ft_gte.py OUT --model Alibaba-NLP/gte-large-en-v1.5 --dst OUT/models/gte-ft
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--model', default='Alibaba-NLP/gte-large-en-v1.5')
    ap.add_argument('--dst', required=True)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--bq', type=int, default=16)
    ap.add_argument('--P', type=int, default=2)
    ap.add_argument('--H', type=int, default=3)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--temp', type=float, default=0.05)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--trust', action='store_true')
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    O = a.out
    c = pd.read_parquet(f'{O}/corpus/train_rest.parquet')
    c = c[~c.is_index].reset_index(drop=True)
    rq = pd.read_parquet(f'{O}/ft/train_rest_reqs.parquet')
    rq = rq.assign(title=[(t if isinstance(t, str) and t.strip() else str(s)) for t, s in zip(rq.title, rq.standard_id)])
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust)
    from icer.encoders import fix_remote_buffers
    model = fix_remote_buffers(AutoModel.from_pretrained(a.model, trust_remote_code=a.trust).cuda())
    dt = torch.bfloat16 if a.bf16 else torch.float16

    def enc(texts, grad=True):
        b = tok(texts, padding=True, truncation=True, max_length=a.max_len, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=dt):
            h = model(**b).last_hidden_state[:, 0]
        return Fn.normalize(h.float(), dim=-1)

    # hard negatives under the base model
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        E = []
        order = np.argsort(c.n_char.to_numpy())
        embs = np.zeros((len(c), model.config.hidden_size), dtype=np.float32)
        for i in range(0, len(c), 64):
            ix = order[i:i + 64]
            embs[ix] = enc(c.text.iloc[ix].tolist()).cpu().numpy()
        Q = np.concatenate([enc(rq.title.iloc[i:i + 128].tolist()).cpu().numpy() for i in range(0, len(rq), 128)])
    print('mined embeddings', round(time.time() - t0), 's', flush=True)
    items = []
    for j, r in enumerate(rq.itertuples()):
        g = set(map(int, str(r.gold_pages).split()))
        sub = c.index[c.report == r.report].to_numpy()
        pos = [i for i in sub if c.page[i] in g]
        if not pos:
            continue
        neg = [i for i in sub[np.argsort(-(embs[sub] @ Q[j]))] if c.page[i] not in g][:30]
        items.append((r.title, r.report, g, pos, neg))
    print(len(items), 'training requirements', flush=True)
    model.train()
    if hasattr(model, 'gradient_checkpointing_enable'):
        try:
            model.gradient_checkpointing_enable()
        except Exception as e:  # noqa: BLE001
            print('no gradient checkpointing:', e)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(items) / a.bq)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    scaler = torch.cuda.amp.GradScaler(enabled=not a.bf16)
    step = 0
    for ep in range(a.epochs):
        random.shuffle(items)
        for b0 in range(0, len(items), a.bq):
            batch = items[b0:b0 + a.bq]
            pid, qs = [], []
            for title, rep, g, pos, neg in batch:
                qs.append(title)
                pid += random.sample(pos, min(a.P, len(pos))) + random.sample(neg, min(a.H, len(neg)))
            pid = list(dict.fromkeys(pid))
            qv = enc(qs)
            pv = enc(c.text.iloc[pid].tolist())
            S = qv @ pv.T / a.temp
            M = torch.tensor([[c.report[i] == rep and c.page[i] in g for i in pid] for _, rep, g, _, _ in batch], device='cuda')
            loss = -(torch.logsumexp(S.masked_fill(~M, -1e4), 1) - torch.logsumexp(S, 1)).mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 20 == 0:
                print(f'ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s', flush=True)
    os.makedirs(a.dst, exist_ok=True)
    model.save_pretrained(a.dst)
    tok.save_pretrained(a.dst)
    print('saved', a.dst, round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
