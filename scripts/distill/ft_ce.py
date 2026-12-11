"""ICER-D: fine-tune the cross-encoder (bge-reranker-v2-m3) on the LLM's judgments of the training reports.

Usage: torchrun --nproc_per_node 4 ft_ce.py OUT --model RERANKER_DIR --dst DIR [--labels llm|page] [--epochs 1]
       [--lr 2e-5] [--bs 8] [--accum 4] [--max-len 512] [--n-val 20000] [--train-emb] [--seed 0]
Reads OUT/distill_pairs.parquet (prep_distill.py pairs) and OUT/corpus/train_rest.parquet. The pairs are the
(title or aspect query, chunk) pairs that score_pools.py scores, so the model replaces the cross-encoder there
(score_pools.py --cross-model DIR). Loss: binary cross-entropy of the logit against y_llm (soft labels: ICER-D) or
against y_page (the requirement-level page labels, the supervision of ICER's calibration: the control that keeps
the training pairs and changes only the labels). Validation on the held-out reports: AUROC of the logit against
y_llm >= 0.5 and against y_page, for the initial and the fine-tuned model. Writes DIR (model, tokenizer) and
DIR/train_log.json.
Speed on GPUs without NVLink (4 x L4): the gradient all-reduce, not the compute, bounds plain DDP here. The word
embeddings (250k x 1024, 45% of the weights, almost all zero gradient in a batch) stay frozen unless --train-emb,
gradients are accumulated over --accum micro-batches without synchronisation, and DDP sends them in bf16.
"""
import argparse
import contextlib
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def batches(order, lens, bs, rng, mega=50):
    """Length-bucketed batches: sort mega-batches of bs * mega pairs by length, cut, shuffle the batches."""
    out = []
    for s in range(0, len(order), bs * mega):
        blk = order[s:s + bs * mega]
        blk = blk[np.argsort(lens[blk], kind='stable')]
        out += [blk[i:i + bs] for i in range(0, len(blk), bs)]
    rng.shuffle(out)
    return out


@torch.inference_mode()
def score(model, tok, q, p, dev, max_len, bs=64):
    model.eval()
    lens = np.array([len(a) + len(b) for a, b in zip(q, p)])
    order = np.argsort(-lens)
    out = np.zeros(len(q), dtype=np.float32)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        enc = tok([q[j] for j in idx], [p[j] for j in idx], padding=True, truncation='only_second', max_length=max_len,
                  return_tensors='pt').to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out[idx] = model(**enc).logits.view(-1).float().cpu().numpy()
    return out


def validate(model, tok, V, text, dev, max_len, rank, world):
    sh = V.iloc[rank::world]
    s = score(model, tok, sh['query'].tolist(), [text[u] for u in sh.uid], dev, max_len)
    parts = [None] * world
    payload = list(zip(sh.index.tolist(), s.tolist()))
    if world > 1:
        dist.all_gather_object(parts, payload)
    else:
        parts = [payload]
    sc = pd.Series(dict(x for part in parts for x in part)).reindex(V.index).to_numpy()
    res = {}
    for name, m in [('title', V.j.to_numpy() < 0), ('aspect', V.j.to_numpy() >= 0)]:
        yl, yp = V.y_llm.to_numpy()[m] >= 0.5, V.y_page.to_numpy()[m] > 0.5
        res[name] = dict(n=int(m.sum()), auroc_llm=float(roc_auc_score(yl, sc[m])) if 0 < yl.sum() < m.sum() else None,
                         auroc_page=float(roc_auc_score(yp, sc[m])) if 0 < yp.sum() < m.sum() else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--model', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--labels', default='llm', choices=['llm', 'page'])
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--bs', type=int, default=8, help='pairs per GPU and micro-batch')
    ap.add_argument('--accum', type=int, default=4, help='micro-batches per optimizer step')
    ap.add_argument('--train-emb', action='store_true', help='also train the word embeddings')
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--warmup', type=float, default=0.05)
    ap.add_argument('--n-val', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    if world > 1:
        dist.init_process_group('nccl')
    torch.cuda.set_device(local)
    dev = torch.device('cuda', local)
    torch.manual_seed(a.seed)
    P = pd.read_parquet(f'{a.out}/distill_pairs.parquet')
    c = pd.read_parquet(f'{a.out}/corpus/train_rest.parquet')
    text = dict(zip(c.uid, c.text))
    T = P[~P.val].reset_index(drop=True)
    V = P[P.val]
    V = V.sample(min(a.n_val, len(V)), random_state=a.seed).reset_index(drop=True)
    y = (T.y_llm if a.labels == 'llm' else T.y_page).to_numpy(dtype=np.float32)
    lens = np.array([len(q) + len(text[u]) for q, u in zip(T['query'], T.uid)])
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, torch_dtype=torch.float32).to(dev)
    if not a.train_emb:
        model.get_input_embeddings().weight.requires_grad_(False)
    log = dict(args=vars(a), n_train=len(T), n_val=len(V), world=world,
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    log['val_before'] = validate(model, tok, V, text, dev, a.max_len, rank, world)
    if rank == 0:
        print('before', json.dumps(log['val_before']), flush=True)
    ddp = model
    if world > 1:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])
        ddp.register_comm_hook(None, default_hooks.bf16_compress_hook)
    rng = np.random.default_rng(a.seed)
    n_ep = math.ceil(a.epochs)
    plan = []
    for ep in range(n_ep):
        order = rng.permutation(len(T))
        if ep == n_ep - 1 and a.epochs < n_ep:
            order = order[:int(len(T) * (a.epochs - ep))]
        bl = [b[rank::world] for b in batches(order, lens, a.bs * world, rng) if len(b) == a.bs * world]
        plan += [bl[i:i + a.accum] for i in range(0, len(bl) - a.accum + 1, a.accum)]
    steps = len(plan)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    warm = max(1, int(a.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    lossf = torch.nn.BCEWithLogitsLoss()
    t0, run = time.time(), []
    ddp.train()
    for s, mbs in enumerate(plan):
        tot = 0.0
        for k, b in enumerate(mbs):
            enc = tok([T['query'][i] for i in b], [text[T.uid[i]] for i in b], padding=True, truncation='only_second',
                      max_length=a.max_len, return_tensors='pt').to(dev)
            sync = k == len(mbs) - 1 or world == 1
            with (contextlib.nullcontext() if sync else ddp.no_sync()):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logit = ddp(**enc).logits.view(-1)
                loss = lossf(logit.float(), torch.from_numpy(y[b]).to(dev)) / len(mbs)
                loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run.append(tot)
        if rank == 0 and (s + 1) % 50 == 0:
            el = time.time() - t0
            print(f'step {s + 1}/{steps} loss {np.mean(run[-50:]):.4f} {(s + 1) * a.bs * world * a.accum / el:.0f} pairs/s '
                  f'eta {el / (s + 1) * (steps - s - 1) / 60:.0f} min', flush=True)
    log['train_s'] = time.time() - t0
    log['steps'] = steps
    log['loss_last'] = float(np.mean(run[-50:])) if run else None
    log['val_after'] = validate(model, tok, V, text, dev, a.max_len, rank, world)
    if rank == 0:
        print('after', json.dumps(log['val_after']), flush=True)
        os.makedirs(a.dst, exist_ok=True)
        model.save_pretrained(a.dst)
        tok.save_pretrained(a.dst)
        json.dump(log, open(f'{a.dst}/train_log.json', 'w'), indent=1)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
