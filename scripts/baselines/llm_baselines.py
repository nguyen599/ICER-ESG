"""LLM-based baselines on cached std pools: SetR and IRCoT-style iterative retrieval.

SetR (Lee et al., 2025): the released selection instruction with information-requirement identification
(selection_IRI in LGAI-Research/SetR), applied with our LLM to the Hybrid+CE top 20 (the fine-tuned
selector is not released). The selected passages are taken in output order; if fewer than the budget
are selected, the rest is filled with the Hybrid+CE ranking.
IRCoT-style (Trivedi et al., 2023): starting from the Hybrid+CE ranking, the LLM writes up to R follow-up
queries from the retrieved text; each query retrieves its hybrid top M chunks, re-ranked by the
cross-encoder against that query; the final list interleaves the round lists.

Usage: CUDA_VISIBLE_DEVICES=1 python -I scripts/baselines/llm_baselines.py OUT --corpus test_gri --variant std_s0 --methods setr,ircot
       --url http://localhost:8000 [--dense-model P --cross-model P] [--tok-file TOKENS.parquet] [--tag T]
Rows tok_*: filled to the budget B with tokens counted as characters / 4; with --tok-file (columns uid, ntok: tokens
of the reader's tokenizer), also rows tokx_* filled with the exact counts. Every row stores its selection (column
sel), and OUT/results/..._lists.pkl keeps each requirement's full candidate order.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.core import dedup_rank, fill_budget, set_metrics  # noqa: E402
from icer.llm_client import LLM, parse_json  # noqa: E402
from scripts.selection.run_select import gold_of, load_pools  # noqa: E402

SETR_SYS = 'You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query.'
SETR_IRI = ("I will provide you with {num} passages, each indicated by a numerical identifier []. Select the passages based on "
            "their relevance to the search query: {question}.\n\n{context}\n\nSearch Query: {question}.\n\n"
            "Please follow the steps below:\nStep 1. Please list up the information requirements to answer the query.\n"
            "Step 2. for each requirement in Step 1, find the passages that has the information of the requirement.\n"
            "Step 3. Choose the passages that mostly covers clear and diverse informations to answer the query. Number of "
            "passages is unlimited. The format of final output should be '### Final Selection: [] []', e.g., ### Final "
            "Selection: [4] [2].")
IRCOT = """A sustainability report must disclose: {question}.
Passages retrieved so far (first sentences):
{passages}

Write one short search query for information that the requirement asks for and that the passages above do
not yet contain. Return JSON: {{"query": "..."}}"""


def first_words(t, n=30):
    return ' '.join(t.split()[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--variant', default='std_s0')
    ap.add_argument('--methods', default='setr,ircot')
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--B', type=int, default=4096)
    ap.add_argument('--n-setr', type=int, default=20)
    ap.add_argument('--R', type=int, default=2)
    ap.add_argument('--M', type=int, default=30)
    ap.add_argument('--dense-model', default='BAAI/bge-m3')
    ap.add_argument('--cross-model', default='BAAI/bge-reranker-v2-m3')
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--tok-file', default='', help='parquet with uid, ntok (exact token counts); adds tokx_* rows')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    O, K = a.out, a.k
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    nchar = dict(zip(corpus.uid, corpus.n_char))
    text_of = dict(zip(corpus.uid, corpus.text))
    ntok = {}
    if a.tok_file:
        tf = pd.read_parquet(a.tok_file)
        ntok = dict(zip(tf.uid, tf.ntok))
    lists_out = {}
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only]
    P = load_pools(O, a.corpus, a.variant)
    reqs = reqs[reqs.rid.isin(P)]
    llm = LLM(a.url, a.model)
    rows, cost = [], {}

    def ce_rank(rec):
        ct = rec['ce_title']
        return sorted(rec['hybrid'], key=lambda u: -ct[u])

    def add(r, method, sel, ranked=None, **ex):
        base = dict(rid=r.rid, report=r.report, split=r.split, delta=r.delta, n_gold=r.n_gold, topic=r.topic)
        m = set_metrics([page_of[u] for u in sel], None if ranked is None else [page_of[u] for u in ranked], gold_of(r), len(sel))
        if method.startswith('tok'):  # tokens used, by both counts
            ex = dict(ex, tokens_c4=float(sum(nchar[u] for u in sel) / 4.0))
            if ntok:
                ex['tokens_exact'] = float(sum(ntok[u] for u in sel))
        rows.append({**base, 'method': method, **m, **ex, 'sel': ' '.join(sel)})  # sel: input of reader.py

    def add_budget(r, name, order):
        """Budget rows of one candidate order: characters / 4 (tok_) and, with --tok-file, exact tokens (tokx_)."""
        L = np.array([nchar[u] / 4.0 for u in order])
        add(r, f'tok_{name}', [order[i] for i in fill_budget(range(len(order)), L, a.B)])
        if ntok:
            Lx = np.array([float(ntok[u]) for u in order])
            add(r, f'tokx_{name}', [order[i] for i in fill_budget(range(len(order)), Lx, a.B)])
        lists_out.setdefault(r.rid, {})[name] = list(order)

    def fill(order, fallback):
        out = list(dict.fromkeys(list(order) + list(fallback)))
        return out

    methods = a.methods.split(',')
    if 'setr' in methods:
        t0 = time.time()

        def run_setr(r):
            cand = ce_rank(P[r.rid])[:a.n_setr]
            ctx = '\n\n\n'.join(f'[{i + 1}] ' + ' '.join(text_of[u].split()) for i, u in enumerate(cand))
            q = f'{r.standard_id} {r.title}'.strip()
            res = llm.chat(SETR_IRI.format(num=len(cand), question=q, context=ctx), system=SETR_SYS, temperature=0.0, max_tokens=4096)
            txt = res['text']
            tail = txt[txt.rfind('Final Selection'):] if 'Final Selection' in txt else txt[-300:]
            ids = [int(x) - 1 for x in re.findall(r'\[(\d+)\]', tail)]
            sel = [cand[i] for i in dict.fromkeys(ids) if 0 <= i < len(cand)]
            return r, sel, res

        with ThreadPoolExecutor(a.workers) as ex:
            outs = list(ex.map(run_setr, reqs.itertuples()))
        for r, sel, res in outs:
            full = fill(sel, ce_rank(P[r.rid]))
            add(r, 'setr', full[:K], n_raw=len(sel), ptok=res['prompt_tokens'], ctok=res['completion_tokens'], lat=res['latency'])
            add_budget(r, 'setr', full)
            add(r, 'setr_only', sel[:K])
            lists_out[r.rid]['setr_raw'] = list(sel)
        cost['setr'] = dict(calls=len(outs), ptok=float(np.mean([o[2]['prompt_tokens'] for o in outs])),
                            ctok=float(np.mean([o[2]['completion_tokens'] for o in outs])), lat=float(np.mean([o[2]['latency'] for o in outs])),
                            n_raw=float(np.mean([len(o[1]) for o in outs])), wall=time.time() - t0)
        print('setr', cost['setr'], flush=True)

    if 'ircot' in methods:
        from icer.encoders import Cross, Dense
        from scripts.indexing.score_pools import Report, rrf
        dense, cross = Dense(a.dense_model), Cross(a.cross_model)
        emb = np.load(f'{O}/emb/{a.corpus}_bge-m3.npy')
        t0 = time.time()
        lists = {r.rid: [ce_rank(P[r.rid])] for r in reqs.itertuples()}
        st = {r.rid: dict(calls=0, ptok=0, ctok=0, lat=0.0) for r in reqs.itertuples()}
        for t in range(1, a.R + 1):
            def run_q(r):
                seen = list(dict.fromkeys(u for lst in lists[r.rid] for u in lst[:K // (t) if t else K]))[:K]
                ps = '\n'.join(f'- {first_words(text_of[u])}' for u in seen)
                res = llm.chat(IRCOT.format(question=f'{r.standard_id} {r.title}'.strip(), passages=ps), temperature=0.0,
                               max_tokens=80, schema={'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']})
                js = parse_json(res['text']) or {}
                return r, str(js.get('query') or r.title), res

            with ThreadPoolExecutor(a.workers) as ex:
                outs = list(ex.map(run_q, reqs.itertuples()))
            for rep, g in corpus[~corpus.is_index].groupby('report'):
                todo = [(r, q) for r, q, _ in outs if r.report == rep]
                if not todo:
                    continue
                Rp = Report(g, emb)
                qs = [q for _, q in todo]
                qv = dense.encode(qs, prefix='')
                bm, de = Rp.bm25(qs, a.M), Rp.dense(qv, a.M)
                hy = [[Rp.uids[c] for c in rrf(b, d)[:a.M]] for b, d in zip(bm, de)]
                pairs = [(q, text_of[u]) for (_, q), h in zip(todo, hy) for u in h]
                sc = cross.score(pairs)
                o = 0
                for (r, q), h in zip(todo, hy):
                    s = sc[o:o + len(h)]
                    o += len(h)
                    lists[r.rid].append([h[i] for i in np.argsort(-s)])
            for r, q, res in outs:
                d = st[r.rid]
                d['calls'] += 1
                d['ptok'] += res['prompt_tokens']
                d['ctok'] += res['completion_tokens']
                d['lat'] += res['latency']
        for r in reqs.itertuples():
            ls = lists[r.rid]
            inter = []
            for i in range(max(len(x) for x in ls)):
                for x in ls:
                    if i < len(x) and x[i] not in inter:
                        inter.append(x[i])
            add(r, 'ircot', inter[:K], inter, **st[r.rid])
            add(r, 'ircot_dedup', [inter[i] for i in dedup_rank(range(len(inter)), [page_of[u] for u in inter], K)])
            add_budget(r, 'ircot', inter)
        cost['ircot'] = dict(calls=a.R, wall=time.time() - t0)
    df = pd.DataFrame(rows)
    os.makedirs(f'{O}/results', exist_ok=True)
    stem = f'{O}/results/{a.corpus}_{a.variant}_llmbase_{"-".join(methods)}{a.tag}'
    df.to_csv(f'{stem}.csv', index=False)
    json.dump(cost, open(f'{stem}_cost.json', 'w'), indent=1)
    import pickle
    pickle.dump(lists_out, open(f'{stem}_lists.pkl', 'wb'))
    print(df.groupby('method')[['pcov', 'segcov', 'complete', 'red']].mean().mul(100).round(1).to_string())


if __name__ == '__main__':
    main()
