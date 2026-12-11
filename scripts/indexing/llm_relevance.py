"""Requirement- and aspect-level relevance of candidate chunks judged by the LLM (Section S17).

For every requirement of CORPUS, the LLM reads each chunk of the candidate pool, of the hybrid list and of --extra
(e.g. the sets that other methods select) together with the requirement (identifier and title) and its aspects, and
answers Yes, Partly or No for the requirement as a whole (line R) and for each aspect (lines 1..n). We read the
log-probabilities of the answer token of every line and keep p_yes, p_part and p_no, normalised over the three
answers. One prompt per chunk and requirement keeps the cost at one passage prefill for all aspects. Finished prompts
are cached in OUT/llmrel/{corpus}.jsonl, so an interrupted run resumes.

Usage: python -I scripts/indexing/llm_relevance.py OUT --corpus tune --variant std_s0g --aspects aspects_qwen35_std_s0.json
       --tokenizer MODEL_DIR --url http://localhost:8000,http://localhost:8001 [--extra extra.pkl] [--limit N]
       [--dry-run]
--dry-run: count the prompts and their tokens per requirement (the cost of ICER+LLM, Section 6.3) and call no LLM.
--extra: pickle {rid: [uid, ...]} of further chunks to judge for that requirement.
Writes OUT/llmrel/{corpus}.parquet: rid, uid, j (-1 for the requirement, else the aspect index), p_yes, p_part, p_no.
"""
import argparse
import glob
import json
import math
import os
import pickle
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

SYSTEM = ('You check corporate sustainability reports against disclosure requirements. You are shown one passage of '
          'a report, a disclosure requirement and the elements it asks for. Evidence means that the passage discloses '
          'information that is asked for, such as a policy, a process, a target, a figure or an explanation; a passage '
          'that only mentions the topic is not evidence. Answer Yes, Partly or No for the requirement as a whole and '
          'for each element. Partly means that the passage is on the topic but discloses only a small part of what is '
          'asked, or discloses it only indirectly.')
LINE = re.compile(r'(?:^|\n)\s*(R|\d+)\s*:\s*$')


def user_prompt(text, sid, title, elements):
    lines = '\n'.join(f'{i}. {e}' for i, e in enumerate(elements, 1))
    fmt = '\n'.join(['R: Yes, Partly or No'] + [f'{i}: Yes, Partly or No' for i in range(1, len(elements) + 1)])
    return (f'Passage:\n"""\n{text}\n"""\n\nRequirement: {sid}, {title}\nElements:\n{lines}\n\n'
            f'Does the passage provide evidence for the requirement (line R) and for each element (lines 1 to '
            f'{len(elements)})? Answer in exactly this format, one word per line:\n{fmt}')


def classify(top):
    """top: {token: logprob} at an answer position -> (p_yes, p_part, p_no) normalised, or NaNs."""
    p = [0.0, 0.0, 0.0]
    for tok, lp in top.items():
        t = tok.strip().lower()
        if not t:
            continue
        j = 0 if t.startswith('yes') else 1 if t.startswith('part') else 2 if t.startswith('no') else None
        if j is not None:
            p[j] += math.exp(lp)
    s = sum(p)
    return tuple(v / s for v in p) if s > 1e-6 else (float('nan'),) * 3


def parse(tokens, tops, n):
    """Answer distributions of lines R (-1) and 1..n (0..n-1) from the generated tokens and their top log-probs."""
    out, prefix = {}, ''
    for t, top in zip(tokens, tops):
        m = LINE.search(prefix)
        if m and t.strip():
            j = -1 if m.group(1) == 'R' else int(m.group(1)) - 1
            if -1 <= j < n and j not in out:
                out[j] = classify(top or {})
        prefix += t
    return out


def post(url, body, timeout=900):
    req = urllib.request.Request(f'{url}/v1/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    for attempt in range(6):
        try:
            return json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        except Exception:  # noqa: BLE001 - retry transient server errors
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--variant', default='std_s0g')
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--tokenizer', required=True, help='model directory of the served LLM (chat template)')
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--extra', default='')
    ap.add_argument('--batch', type=int, default=32, help='prompts per request')
    ap.add_argument('--workers', type=int, default=12, help='concurrent requests per replica')
    ap.add_argument('--limit', type=int, default=0, help='first N requirements only (test run)')
    ap.add_argument('--reverse', action='store_true', help='work from the end of the prompt list, so that a second '
                    'machine can share a split; concatenate the caches (.jsonl) and rerun to write the parquet')
    ap.add_argument('--dry-run', action='store_true', help='count prompts and tokens per requirement, call no LLM')
    ap.add_argument('--cache-tag', default='', help='suffix of the cache file, e.g. for the second machine')
    a = ap.parse_args()
    D = a.out
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    corpus = pd.read_parquet(f'{D}/corpus/{a.corpus}.parquet')
    text = dict(zip(corpus.uid, corpus.text))
    reqs = pd.read_parquet(f'{D}/reqs.parquet')
    P = {}
    for f in sorted(glob.glob(f'{D}/pools/{a.corpus}_{a.variant}.*.pkl')):
        P.update(pickle.load(open(f, 'rb')))
    reqs = reqs[(reqs.corpus == a.corpus) & (~reqs.index_only) & reqs.rid.isin(P)]
    if a.limit:
        reqs = reqs.head(a.limit)
    aspects = json.load(open(f'{D}/{a.aspects}'))
    extra = pickle.load(open(a.extra, 'rb')) if a.extra else {}
    jobs = {}  # (rid, uid) -> (sid, title, aspect texts)
    for r in reqs.itertuples():
        rec = P[r.rid]
        add = set(rec.get('added') or [])  # chunks appended by score_pools.py --add-gold are not candidates
        els = [x['aspect'] for x in (aspects.get(r.unit) or [])][:rec['ce_asp'].shape[0]]
        cand = [u for u in list(rec['pool']) + list(rec['hybrid']) + list(extra.get(r.rid, [])) if u not in add]
        for u in dict.fromkeys(u for u in cand if u in text):
            jobs[(r.rid, u)] = (str(r.standard_id), r.title or str(r.standard_id), els)
    os.makedirs(f'{D}/llmrel', exist_ok=True)
    cache = f'{D}/llmrel/{a.corpus}{a.cache_tag}.jsonl'
    done = {}
    if os.path.exists(cache):
        for line in open(cache):
            d = json.loads(line)
            done[(d['rid'], d['uid'])] = d
    todo = [k for k in jobs if k not in done][::-1 if a.reverse else 1]
    print(len(reqs), 'requirements,', len(jobs), 'prompts,', len(todo), 'to do', flush=True)
    urls = [u.rstrip('/') for u in a.url.split(',')]
    mark = '<<USER>>'  # the chat template is rendered once around a placeholder for the user message
    pre, post_ = tok.apply_chat_template([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': mark}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False).split(mark)
    print('generation prompt ends with', repr(post_[-40:]), flush=True)
    if a.dry_run:
        ks = list(jobs)
        n_tok = [len(x) for x in tok([pre + user_prompt(text[k[1]], *jobs[k]) + post_ for k in ks],
                                     add_special_tokens=False)['input_ids']]
        d = pd.DataFrame(dict(rid=[k[0] for k in ks], tok=n_tok, out=[4 * (len(jobs[k][2]) + 1) + 6 for k in ks]))
        g = d.groupby('rid').agg(calls=('tok', 'size'), tok=('tok', 'sum'), out=('out', 'sum'))
        print(f'{len(g)} requirements: {g.calls.mean():.1f} prompts, {g.tok.mean():.0f} prompt tokens and at most '
              f'{g.out.mean():.0f} completion tokens per requirement ({d.tok.mean():.0f} tokens per prompt)')
        return
    lock, fout, t0, n_done = threading.Lock(), open(cache, 'a'), time.time(), [0]

    def run(url, ks):
        n = max(len(jobs[k][2]) for k in ks)
        body = dict(model=a.model, prompt=[pre + user_prompt(text[k[1]], *jobs[k]) + post_ for k in ks],
                    max_tokens=4 * (n + 1) + 6, temperature=0.0, logprobs=10)
        r = post(url, body)
        out = []
        for ch in r['choices']:
            k = ks[ch['index']]
            lp = ch.get('logprobs') or {}
            got = parse(lp.get('tokens') or [], lp.get('top_logprobs') or [], len(jobs[k][2]))
            out.append(dict(rid=k[0], uid=k[1], n=len(jobs[k][2]), text=ch.get('text', ''),
                            p={str(j): v for j, v in got.items()}))
        with lock:
            for d in out:
                fout.write(json.dumps(d) + '\n')
                done[(d['rid'], d['uid'])] = d
            n_done[0] += len(ks)
            if n_done[0] // 5000 != (n_done[0] - len(ks)) // 5000:
                fout.flush()
                el = time.time() - t0
                print(f'{n_done[0]} of {len(todo)} in {el:.0f} s ({n_done[0] / el:.1f}/s)', flush=True)

    pools = [ThreadPoolExecutor(a.workers) for _ in urls]  # one executor per replica, so that all replicas work
    futs = [pools[i % len(urls)].submit(run, urls[i % len(urls)], todo[s:s + a.batch])
            for i, s in enumerate(range(0, len(todo), a.batch))]
    for f in futs:
        f.result()
    for ex in pools:
        ex.shutdown()
    fout.close()
    rows, miss = [], 0
    for k in jobs:
        d = done[k]
        for j in range(-1, d['n']):
            v = d['p'].get(str(j))
            miss += v is None or v[0] != v[0]
            py, pp, pn = v if v is not None else (float('nan'),) * 3
            rows.append(dict(rid=k[0], uid=k[1], j=j, p_yes=py, p_part=pp, p_no=pn))
    df = pd.DataFrame(rows)
    df.to_parquet(f'{D}/llmrel/{a.corpus}.parquet', index=False)
    print(f'wrote {len(df)} judgments of {len(jobs)} prompts; {100 * miss / max(1, len(df)):.2f}% unparsed; '
          f'mean p_yes {df.p_yes.mean():.3f} (requirement {df[df.j == -1].p_yes.mean():.3f}); {time.time() - t0:.0f} s',
          flush=True)


if __name__ == '__main__':
    main()
