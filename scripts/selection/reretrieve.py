"""ICER with gap-driven re-retrieval (Section 4.5, Algorithm 1) on cached pools.

Each round: aspects with cov_a(S) < tau are rewritten into 3 queries by one LLM call per requirement;
every query retrieves its hybrid top M' chunks, the cross-encoder scores them against the query, new
chunks are also scored against every original aspect query, r(a,c) <- max(r(a,c), CE(q',c)); then
greedy is restarted and continued and the better set is kept (Proposition 2).
With --taus t1,t2,.. and R=1 the rewrite is run once for the aspects below max(tau) and the
per-tau results use the queries of the aspects below each tau (tuning approximation).

Usage (paper settings): CUDA_VISIBLE_DEVICES=0 python -I scripts/selection/reretrieve.py OUT --corpus test_gri --variant std_s0
       --aspects aspects_qwen35_std_s0.json --platt platt_tune_std_s0_rank.json --lam 0.1 --beta 0.5,0.25,0.25
       --w0 0 --gamma 0.5 --tau 0.7 --R 2 --url http://localhost:8000,http://localhost:8001 --tag rr2
       [--budget k|tok] [--rule gain|ratio] [--tok-file OUT/tokens_qwen35.parquet] [--branch both|restart|continue]
ICER-FT: --variant ft_s0 --dense-model out/models/gte-ft --emb-name gte-ft --tag ftrr2 (chunk embeddings
         OUT/emb/{corpus}_gte-ft.npy; pools built with score_pools --variant ft_s0 --emb-name gte-ft)
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.core import Coverage, greedy, set_metrics  # noqa: E402
from icer.llm_client import LLM, parse_json  # noqa: E402
from scripts.selection.run_select import Req, drop_added, gold_of, load_pools, rank_feats, sigmoid, title_rank_feats  # noqa: E402

PROMPT = """A report must disclose: {ident} {title}.
The following aspects were not found in the passages retrieved so far:
{aspects}
Section titles of the report (may be empty): {sections}
Opening sentences of the passages already selected:
{openings}

For each aspect, write 3 short search queries that would find the passage
in this report: use other wordings, likely table headers or indicator
names, and the report's own section titles where relevant. Do not repeat
the content of the passages already selected. Return JSON:
{{"<aspect number>": ["query 1", "query 2", "query 3"], ...}}"""


def first_sentence(t, n=30):
    w = t.replace('<', ' ').split()
    s = ' '.join(w[:n])
    for p in ['. ', '? ', '! ']:
        if p in s[20:]:
            s = s[:s.index(p, 20) + 1]
            break
    return s


class Cache:
    def __init__(self, path):
        self.path, self.d, self.lock = path, {}, threading.Lock()
        if os.path.exists(path):
            for line in open(path):
                x = json.loads(line)
                self.d[x['key']] = x
        self.f = open(path, 'a')

    def get(self, key):
        return self.d.get(key)

    def put(self, key, val):
        with self.lock:
            self.d[key] = val
            self.f.write(json.dumps(val) + '\n')
            self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--unit-mode', default='std')
    ap.add_argument('--platt', required=True)
    ap.add_argument('--lam', type=float, default=0.1)
    ap.add_argument('--beta', default='0,0.5,0.5')
    ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--taus', default='')
    ap.add_argument('--R', type=int, default=2)
    ap.add_argument('--Mp', type=int, default=20)
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--B', type=int, default=4096)
    ap.add_argument('--budget', default='k', choices=['k', 'tok'])
    ap.add_argument('--rule', default='gain', choices=['gain', 'ratio'],
                    help='token budget: add the fitting candidate with the largest gain (default) or gain per token')
    ap.add_argument('--tok-file', default='', help='parquet uid, ntok: chunk lengths in reader tokens (else chars / 4)')
    ap.add_argument('--branch', default='both', choices=['both', 'restart', 'continue'])
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--dense-model', default='BAAI/bge-m3')
    ap.add_argument('--cross-model', default='BAAI/bge-reranker-v2-m3')
    ap.add_argument('--emb-name', default='bge-m3', help='chunk embeddings of the dense retriever (OUT/emb/{corpus}_{name}.npy)')
    ap.add_argument('--dense-trust', action='store_true', help='trust_remote_code for the dense model (gte)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--drop-added', action='store_true', help='remove the chunks appended by score_pools.py --add-gold')
    ap.add_argument('--w0', type=float, default=0.0)
    ap.add_argument('--gamma', type=float, default=0.0)
    ap.add_argument('--tier', default='text', choices=['text', 'pdf'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    from icer.encoders import Cross, Dense
    from scripts.indexing.score_pools import Report, aspect_query, rrf
    O = a.out
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    nchar = dict(zip(corpus.uid, corpus.n_char))
    tlen = {u: n / 4.0 for u, n in nchar.items()}
    if a.tok_file:
        tf = pd.read_parquet(a.tok_file)
        tlen.update({u: float(n) for u, n in zip(tf.uid, tf.ntok) if u in tlen})
    text_of = dict(zip(corpus.uid, corpus.text))
    emb = np.load(f'{O}/emb/{a.corpus}_{a.emb_name}.npy')
    aux = pickle.load(open(f'{O}/emb/aux_bge-m3.pkl', 'rb'))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & ~reqs.index_only]
    P = load_pools(O, a.corpus, a.variant)
    if a.drop_added:
        P = {k: drop_added(v) for k, v in P.items()}
    reqs = reqs[reqs.rid.isin(P)]
    if a.limit:
        reqs = reqs.groupby('report').head(a.limit)
    reqs = reqs.sort_values('rid').iloc[a.shard::a.nshards]
    aspects = json.load(open(f'{O}/{a.aspects}'))
    pl = json.load(open(f'{O}/{a.platt}'))
    from icer.prior import load_contexts
    ctxs = load_contexts(O, a.corpus, corpus, aux, a.tier)
    beta = tuple(float(x) for x in a.beta.split(','))
    taus = [float(x) for x in a.taus.split(',')] if a.taus else [a.tau]
    tau_q = max(taus)
    K, B = a.k, a.B
    llm = LLM(a.url, a.model)
    os.makedirs(f'{O}/cache', exist_ok=True)
    cache = Cache(f'{O}/cache/rewrite_{a.model}.jsonl')
    dense, cross = Dense(a.dense_model, trust_remote_code=a.dense_trust), Cross(a.cross_model)
    # relevance model of the pool (run_select.Req): calibrated CE [+ hybrid rank], gated by title relevance
    rank_mode = pl.get('rel', 'ce') == 'ce+rank'
    PA, PT = pl['aspect'], pl['title']

    def cal(p, ce, feats):
        if rank_mode:
            c = np.asarray(p['coef'])
            return sigmoid(c[0] * ce + feats @ c[1:] + p['b'])
        return sigmoid(p['a'] * ce + p['b'])

    def gate(ra, rt):
        return ra ** (1 - a.gamma) * rt ** a.gamma if a.gamma > 0 else ra

    def rel_query(score, j, rt):
        """r(q', c) of a rewritten query: aspect calibration with rank j in the query's own hybrid list, gated."""
        return float(gate(cal(PA, score, np.array([np.log1p(j), 0.0])), rt))

    # ---- state per requirement
    st = {}
    for r in reqs.itertuples():
        unit = f'TITLE|{r.standard_id}|{r.title}' if a.unit_mode == 'title' else r.unit
        asp = aspects.get(unit) or []
        rec = P[r.rid]
        if not asp or rec['ce_asp'].shape[0] == 0:
            continue
        q = Req(r, rec, asp, pl, ctxs[r.report], page_of, tlen, aux, w0=a.w0, gamma=a.gamma)
        o0 = 1 if a.w0 > 0 else 0  # row 0 of R is the title when w0 > 0
        st[r.rid] = dict(r=r, q=q, rec=rec, o0=o0, pool=list(q.pool), R=q.R.copy(), Rt=np.array(q.Rt, dtype=np.float64),
                         S=None, calls=0, ptok=0, ctok=0, lat=0.0, queries=[])

    def select(s, S_prev=None):
        q = s['q']
        pages = np.array([page_of[u] for u in s['pool']])
        F = Coverage(s['R'], pages, q.w, pi=q.pi(beta, s['pool']), lam=a.lam)
        length = np.array([tlen[u] for u in s['pool']])
        kw = dict(k=K) if a.budget == 'k' else dict(B=B, length=length, rule=a.rule)
        S_new, v_new = greedy(F, **kw)
        if S_prev is None:
            return S_new, v_new, F, dict(v_new=v_new, v_cont=np.nan)
        S_cont, v_cont = greedy(F, S0=S_prev, **kw)
        if a.branch == 'restart':
            S, v = S_new, v_new
        elif a.branch == 'continue':
            S, v = S_cont, v_cont
        else:
            S, v = (S_cont, v_cont) if v_cont >= v_new else (S_new, v_new)
        return S, v, F, dict(v_new=v_new, v_cont=v_cont, chose_cont=float(v_cont >= v_new))

    rows = []

    def record(s, S, v, F, t, extra=None, method=None):
        r = s['r']
        sel = [s['pool'][i] for i in S]
        m = set_metrics([page_of[u] for u in sel], None, gold_of(r), len(sel))
        cov = F.cov(F.state(S))
        rows.append(dict(rid=r.rid, report=r.report, split=r.split, delta=r.delta, n_gold=r.n_gold, topic=r.topic,
                         method=method or f'icer_R{t}', round=t, F=v, wcov=float(s['q'].w @ cov), pool=len(s['pool']),
                         n_unc=int((cov < a.tau).sum()), calls=s['calls'], ptok=s['ptok'], ctok=s['ctok'], llm_lat=s['lat'],
                         tokens=float(sum(tlen[u] for u in sel)), sel=' '.join(sel),
                         acov=' '.join(f'{x:.3f}' for x in cov), **m, **(extra or {})))

    t0 = time.time()
    for s in st.values():
        S, v, F, ex = select(s)
        s['S'] = S
        record(s, S, v, F, 0)
    print(f'round 0: {len(st)} reqs {time.time() - t0:.0f}s', flush=True)

    for t in range(1, a.R + 1):
        # ---- rewrite prompts
        jobs = []
        for rid, s in st.items():
            q = s['q']
            pages = np.array([page_of[u] for u in s['pool']])
            F = Coverage(s['R'], pages, q.w)
            cov = F.cov(F.state(s['S']))
            U = [i for i in range(s['o0'], len(q.asp)) if cov[i] < tau_q]
            s['U'], s['cov'] = U, cov
            if not U:
                continue
            asp_txt = '\n'.join(f"{j + 1}. {q.asp[i]['aspect']} (search terms: {', '.join(q.asp[i].get('terms', [])[:6])})"
                                for j, i in enumerate(U))
            secs = '; '.join(s['q'].ctx.titles)[:1500]
            opens = '\n'.join(f'- {first_sentence(text_of[s["pool"][i]])}' for i in s['S'])
            prompt = PROMPT.format(ident=s['r'].standard_id, title=s['r'].title or '', aspects=asp_txt,
                                   sections=secs, openings=opens)
            jobs.append((rid, prompt, len(U)))

        def run(job):
            rid, prompt, nu = job
            key = hashlib.sha1(prompt.encode()).hexdigest()
            hit = cache.get(key)
            if hit is None:
                schema = {'type': 'object', 'properties': {str(j + 1): {'type': 'array', 'items': {'type': 'string'},
                                                                         'minItems': 1, 'maxItems': 3} for j in range(nu)},
                          'required': [str(j + 1) for j in range(nu)]}
                res = llm.chat(prompt, temperature=0.0, max_tokens=150 * nu + 50, schema=schema)
                hit = dict(key=key, text=res['text'], ptok=res['prompt_tokens'], ctok=res['completion_tokens'], lat=res['latency'])
                if res['text']:
                    cache.put(key, hit)
            return rid, hit

        t1 = time.time()
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            outs = list(ex.map(run, jobs))
        nfail = 0
        for rid, hit in outs:
            s = st[rid]
            s['calls'] += 1
            s['ptok'] += hit['ptok']
            s['ctok'] += hit['ctok']
            s['lat'] += hit['lat']
            js = parse_json(hit['text']) or {}
            nfail += not js
            s['newq'] = []  # (aspect index, query)
            for j, i in enumerate(s['U']):
                for qq in (js.get(str(j + 1)) or [])[:3]:
                    if isinstance(qq, str) and qq.strip():
                        s['newq'].append((i, qq.strip()[:300]))
            s['queries'].append(s['newq'])
        print(f'round {t}: {len(jobs)} rewrite calls, {nfail} unparsable, {time.time() - t1:.0f}s', flush=True)

        # ---- retrieval and scoring, one report at a time
        t2 = time.time()
        npairs = 0
        for rep, g in corpus[~corpus.is_index].groupby('report'):
            todo = [s for s in st.values() if s['r'].report == rep and s.get('newq')]
            if not todo:
                continue
            Rp = Report(g, emb)
            allq = [qq for s in todo for _, qq in s['newq']]
            qv = dense.encode(allq, prefix='')
            bm = Rp.bm25(allq, a.Mp)
            de = Rp.dense(qv, a.Mp)
            hy = [[Rp.uids[c] for c in rrf(b, d)[:a.Mp]] for b, d in zip(bm, de)]
            pairs, plan, off = [], [], 0
            for s in todo:
                q = s['q']
                inpool = set(s['pool'])
                lists = hy[off:off + len(s['newq'])]
                off += len(s['newq'])
                new = [u for u in dict.fromkeys(u for h in lists for u in h) if u not in inpool]
                p0 = len(pairs)
                for (i, qq), h in zip(s['newq'], lists):
                    pairs += [(qq, text_of[u]) for u in h]
                p1 = len(pairs)
                for x in q.asp[s['o0']:]:
                    pairs += [(aspect_query(x), text_of[u]) for u in new]
                p2 = len(pairs)
                tnew = [u for u in new if u not in s['rec']['ce_title']]
                title = s['r'].title or str(s['r'].standard_id)
                pairs += [(title, text_of[u]) for u in tnew]
                plan.append((s, lists, new, tnew, p0, p1, p2, len(pairs)))
            sc = cross.score(pairs) if pairs else np.zeros(0)
            npairs += len(pairs)
            for s, lists, new, tnew, p0, p1, p2, p3 in plan:
                q, rec, o0 = s['q'], s['rec'], s['o0']
                m = len(q.asp) - o0
                if new:
                    ct = dict(zip(tnew, sc[p2:p3]))
                    ce_t = np.array([rec['ce_title'][u] if u in rec['ce_title'] else ct[u] for u in new])
                    rt_new = cal(PT, ce_t, title_rank_feats(rec, new))
                    ra = cal(PA, sc[p1:p2].reshape(m, len(new)), rank_feats(rec, m, new)) if rank_mode else \
                        cal(PA, sc[p1:p2].reshape(m, len(new)), None)
                    Rnew = gate(ra, rt_new[None, :])
                    if o0:
                        Rnew = np.vstack([rt_new[None, :], Rnew])
                else:
                    rt_new, Rnew = np.zeros(0), np.zeros((len(q.asp), 0))
                s['pool'] = s['pool'] + new
                s['Rt'] = np.concatenate([s['Rt'], rt_new])
                s['R'] = np.concatenate([s['R'], Rnew], axis=1)
                s['R_orig'] = np.concatenate([s.get('R_orig', q.R), Rnew], axis=1)
                col = {u: j for j, u in enumerate(s['pool'])}
                o = p0
                for (i, qq), h in zip(s['newq'], lists):
                    for j, u in enumerate(h):
                        s['R'][i, col[u]] = max(s['R'][i, col[u]], rel_query(sc[o], j, s['Rt'][col[u]]))
                        o += 1
                s['qpairs'] = (s['newq'], lists, sc[p0:p1].copy())
        print(f'round {t}: scored {npairs} pairs {time.time() - t2:.0f}s', flush=True)

        # ---- selection
        for s in st.values():
            if len(taus) > 1 and t == 1 and s.get('newq'):
                # tau grid: aspect-only relevance plus the query maxima of the aspects below each tau
                newq, lists, qs = s['qpairs']
                col = {u: j for j, u in enumerate(s['pool'])}
                for tau in taus:
                    keep = {i for i in s['U'] if s['cov'][i] < tau}
                    Rt = s['R_orig'].copy()
                    o = 0
                    for (i, qq), h in zip(newq, lists):
                        for j, u in enumerate(h):
                            if i in keep:
                                Rt[i, col[u]] = max(Rt[i, col[u]], rel_query(qs[o], j, s['Rt'][col[u]]))
                            o += 1
                    s_tmp = dict(s, R=Rt)
                    S, v, F, ex = select(s_tmp, s['S'])
                    record(s_tmp, S, v, F, t, ex, method=f'icer_R1_tau{tau}')
            if s.get('newq'):
                S, v, F, ex = select(s, s['S'])
                s['S'] = S
                s['newq'] = []
            else:
                pages = np.array([page_of[u] for u in s['pool']])
                F = Coverage(s['R'], pages, s['q'].w, pi=s['q'].pi(beta, s['pool']), lam=a.lam)
                S, v, ex = s['S'], F.value(F.state(s['S'])), {}
            record(s, S, v, F, t, ex)
    df = pd.DataFrame(rows)
    os.makedirs(f'{O}/results', exist_ok=True)
    tag = (a.tag or f'rr_{a.budget}_{a.branch}') + (f'.{a.shard}' if a.nshards > 1 else '')
    df.to_csv(f'{O}/results/{a.corpus}_{a.variant}_{tag}.csv', index=False)
    json.dump({rid: s['queries'] for rid, s in st.items()}, open(f'{O}/results/{a.corpus}_{a.variant}_{tag}_queries.json', 'w'))
    s = df.groupby('method')[['pcov', 'segcov', 'complete', 'red', 'wcov', 'pool', 'calls']].mean()
    s2 = df[df.delta >= 2].groupby('method')[['pcov', 'complete']].mean().add_suffix('_2')
    print(pd.concat([s, s2], axis=1).round(3).to_string())
    print('total', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
