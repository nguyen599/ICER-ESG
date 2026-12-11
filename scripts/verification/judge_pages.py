"""LLM judge of the verified evaluation (Section 6.5): does a report page disclose what a requirement asks for?

Every pair of OUT/verify/{corpus}_pairs.parquet (verify_pool.py) from --min-prio to --max-prio is sent to an
OpenAI-compatible server (vLLM) with the official text of the requirement and the page text, at temperature 0 with a
JSON schema. The labels and their definitions are those of the LLM judges of the label audit (Yes, Partly, No,
Cannot tell). The probability of each label at the label position is kept as well (from the top log-probabilities,
renormalised over the four labels). Requests of one requirement go to the same server in a row, so the shared prefix
(instructions and requirement) is served from the prefix cache.

Usage: python -I scripts/verification/judge_pages.py OUT --corpus test_gri --url http://localhost:8000[,http://localhost:8001] --model gemma4
       --judge gemma4 [--min-prio 0] [--max-prio 2] [--shard 0/1] [--workers 48]
Appends to OUT/verify/{corpus}_{judge}.{i}-{n}.jsonl (rid, page, label, element, p_yes, p_partly, p_no, p_cannot);
a rerun, with any sharding, skips the pairs already judged in any file of the judge.
"""
import argparse
import glob
import hashlib
import json
import math
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

LABELS = ['Yes', 'Partly', 'No', 'Cannot tell']
MAX_PAGE, MAX_STD = 15000, 6000
GUIDE = """You are an experienced sustainability-reporting analyst who knows the GRI Standards (2016 and 2021 versions) and \
the European Sustainability Reporting Standards (ESRS, Commission Delegated Regulation (EU) 2023/2772, Annex I) in detail. \
You check the evidence pages of a retrieval benchmark.

Task: you are given one disclosure requirement, with its official text, and one page of a sustainability report (text \
extracted from the PDF, so tables may be flattened). Decide whether the page itself discloses information that the \
requirement asks for: think about what the requirement asks an organization to report (its elements, figures, policies, \
processes, targets, descriptions).

Labels:
- Yes: the page discloses information that the requirement asks for, at least one element of it (a figure, a policy, a \
process, a target or a description that the requirement names). Partial answers count as Yes.
- Partly: the page is on the topic of the requirement but does not itself disclose what it asks for (it only mentions \
the topic, refers to another section, or gives context). A content index or table of contents that only lists the \
requirement with a page number is Partly.
- No: the page is unrelated to the requirement.
- Cannot tell: the extracted text is too garbled to judge, for example a table flattened beyond reading.

Rules of thumb:
- Judge only what is on this page, not what other pages say and not whether it is the best page.
- If an analyst would learn something here that the organization must report under this requirement, choose Yes.
- Reference tags printed on a page (such as "ESRS 2 SBM-1-40" or "GRI 201-1") show what the company claims the page \
covers; they are not evidence by themselves. Judge the content.
- You are not told how the page was chosen; judge it on its own merits.
- Read the whole page text before labelling; evidence is often in the middle or at the end.

Illustrative example: requirement GRI 305-1 Direct (Scope 1) GHG emissions; page text "Our direct (Scope 1) emissions \
were 12,340 tCO2e in 2023, 4% below 2022, calculated with the GHG Protocol." -> element "Gross Scope 1 total and \
method", label Yes.

Answer with a JSON object with two fields: element (at most 25 words: the element of the requirement that the page \
discloses, or why it discloses none) and label (Yes, Partly, No or Cannot tell)."""
SCHEMA = {'type': 'object', 'properties': {'element': {'type': 'string'},
                                           'label': {'type': 'string', 'enum': LABELS}},
          'required': ['element', 'label']}


def requirement_block(r, std):
    fw = 'ESRS' if r.corpus.endswith('esrs') else 'GRI'
    key = r.std_key
    src = ('Commission Delegated Regulation (EU) 2023/2772, Annex I' if fw == 'ESRS'
           else f'GRI Standards ({key.split("@")[-1]} version)' if '@' in key else 'GRI Standards')
    text = std[key]['text'][:MAX_STD] if key in std else ''
    return (f'Requirement: {key.split("@")[0]} ({fw})\nTitle: {r.title or r.standard_id}\nStandard version: {src}\n'
            f'Official text of the requirement:\n<requirement_text>\n{text}\n</requirement_text>\nReport: {r.report}\n')


def label_probs(lp):
    """Probabilities of the four labels at the position where the label starts (None if not found)."""
    if not lp:
        return None
    toks = lp.get('content') or []
    acc = ''
    for t in toks:
        if acc.rstrip().endswith('"label":"') or acc.rstrip().endswith('"label": "'):
            p = {}
            for c in t.get('top_logprobs') or []:
                s = c['token'].strip()
                for lab in LABELS:
                    if s and lab.startswith(s) and (lab != 'No' or s == 'No') and lab not in p:
                        p[lab] = math.exp(c['logprob'])
            z = sum(p.values())
            return {lab: p.get(lab, 0.0) / z for lab in LABELS} if z > 0 else None
        acc += t['token']
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--url', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--judge', required=True)
    ap.add_argument('--standards', default='', help='standards.json (default OUT/standards.json)')
    ap.add_argument('--min-prio', type=int, default=0)
    ap.add_argument('--max-prio', type=int, default=2)
    ap.add_argument('--rids', default='', help='CSV with a rid column: judge only these requirements')
    ap.add_argument('--shard', default='0/1', help='i/n: this process judges the requirements whose hash is i mod n')
    ap.add_argument('--workers', type=int, default=48, help='concurrent requests per server')
    ap.add_argument('--max-tokens', type=int, default=120)
    a = ap.parse_args()
    out = a.out
    si, sn = map(int, a.shard.split('/'))
    std = json.load(open(a.standards or f'{out}/standards.json'))
    corp = pd.read_parquet(f'{out}/corpus/{a.corpus}.parquet', columns=['report', 'page', 'text'])
    text = corp.groupby(['report', 'page'], sort=False).text.apply(lambda s: '\n'.join(s)).to_dict()
    reqs = pd.read_parquet(f'{out}/reqs.parquet').set_index('rid')
    P = pd.read_parquet(f'{out}/verify/{a.corpus}_pairs.parquet', columns=['rid', 'report', 'page', 'prio', 'has_text'])
    P = P[(P.prio >= a.min_prio) & (P.prio <= a.max_prio) & P.has_text]
    if a.rids:
        P = P[P.rid.isin(set(pd.read_csv(a.rids).rid))]
    h = {r: int(hashlib.md5(r.encode()).hexdigest(), 16) for r in P.rid.unique()}
    P = P[[h[r] % sn == si for r in P.rid]]
    path = f'{out}/verify/{a.corpus}_{a.judge}.{si}-{sn}.jsonl'
    done = set()
    for f in glob.glob(f'{out}/verify/{a.corpus}_{a.judge}.*.jsonl'):
        for line in open(f):
            try:
                d = json.loads(line)
                if d.get('label') is not None:
                    done.add((d['rid'], d['page']))
            except ValueError:
                pass
    P = P[[(r, p) not in done for r, p in zip(P.rid, P.page)]].sort_values(['prio', 'rid', 'page'])
    urls = a.url.split(',')
    print(f'{a.corpus} shard {a.shard}: {len(P)} pairs to judge ({len(done)} done), {P.rid.nunique()} requirements, '
          f'{len(urls)} servers', flush=True)
    blocks = {r: requirement_block(reqs.loc[r].rename(r), std) for r in P.rid.unique()}
    lock, fo, t0, n = threading.Lock(), open(path, 'a'), time.time(), [0, 0]

    def one(url, rid, page, report):
        body = dict(model=a.model, temperature=0, max_tokens=a.max_tokens, logprobs=True, top_logprobs=8,
                    messages=[{'role': 'system', 'content': GUIDE},
                              {'role': 'user', 'content': blocks[rid] + f'\nPage {page} of the report:\n<page_text>\n'
                               f'{text[(report, page)][:MAX_PAGE]}\n</page_text>\n\nAnswer with the JSON object.'}],
                    response_format={'type': 'json_schema', 'json_schema': {'name': 'judgment', 'schema': SCHEMA}})
        for attempt in range(4):
            try:
                req = urllib.request.Request(url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                             headers={'Content-Type': 'application/json'})
                out = json.loads(urllib.request.urlopen(req, timeout=900).read())
                ch = out['choices'][0]
                lab = json.loads(ch['message']['content'])
                pr = label_probs(ch.get('logprobs')) or {}
                rec = dict(rid=rid, page=int(page), label=lab['label'], element=lab.get('element', '')[:300],
                           **{f'p_{k.split()[0].lower()}': pr.get(k) for k in LABELS},
                           ptok=out.get('usage', {}).get('prompt_tokens'))
                break
            except Exception as e:  # malformed or truncated JSON, server hiccup: retry, then record the failure
                rec = dict(rid=rid, page=int(page), label=None, error=str(e)[:200])
                if attempt < 3:
                    time.sleep(2 + 5 * attempt)
                    body['max_tokens'] = a.max_tokens * 2
        with lock:
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
            n[0] += 1
            n[1] += rec['label'] is None
            if n[0] % 2000 == 0:
                el = time.time() - t0
                print(f'{n[0]} judged ({n[1]} failed), {n[0] / el:.1f}/s, eta {(len(P) - n[0]) / (n[0] / el) / 60:.0f} min',
                      flush=True)

    groups = {u: [] for u in urls}
    for (prio, rid), g in P.groupby(['prio', 'rid'], sort=True):  # every pooled pair first, one requirement at a time
        groups[urls[h[rid] // sn % len(urls)]].append(list(g.itertuples()))

    def feed(u):
        """One server: the first pair of a requirement is sent alone (warm-up), so that its other pairs find the
        shared prefix in the cache; the next requirement's warm-up runs while the current one's pairs are served."""
        ex, sem, futs = ThreadPoolExecutor(a.workers), threading.Semaphore(a.workers), []

        def run(r):
            try:
                one(u, r.rid, r.page, r.report)
            finally:
                sem.release()

        def submit(r):
            sem.acquire()
            f = ex.submit(run, r)
            futs.append(f)
            return f
        gs = groups[u]
        warm = submit(gs[0][0]) if gs else None
        for i, rows in enumerate(gs):
            warm.result()
            for r in rows[1:]:
                submit(r)
            if i + 1 < len(gs):
                warm = submit(gs[i + 1][0])
        for f in futs:
            f.result()
        ex.shutdown()

    feeders = [threading.Thread(target=feed, args=(u,)) for u in urls]
    for t in feeders:
        t.start()
    for t in feeders:
        t.join()
    fo.close()
    print(f'done: {n[0]} judged, {n[1]} failed, {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
