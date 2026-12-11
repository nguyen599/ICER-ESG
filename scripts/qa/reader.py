"""Reader for downstream QA (Section 6.3, Table S11): the same prompt and LLM for every retriever; only the
passages differ. Selected sets come from run_select dumps (*_sel.pkl) or reretrieve CSVs (column sel).

Usage: python -I scripts/qa/reader.py EXT --corpus mmesg --aspects aspects_qwen35_ext.json --url http://localhost:8000
         --sel "Hybrid+CE+dedup=results/mmesg_q_main_sel.pkl:hybrid_ce_dedup" --sel "ICER=results/mmesg_q_icer.csv:icer_R2" ...
Writes EXT/results/{corpus}_reader_{tag}.csv (one row per question and retriever, with wcov for abstention).
With --retry, an answer that hits --max-tokens without parsable JSON (whitespace runaway under
schema-constrained decoding) is requested once more without the schema (same prompt, temperature 0,
--retry-max-tokens) and the JSON is parsed from the text; this applies to every retriever alike and is
recorded in the column retried.
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.llm_client import LLM, parse_json  # noqa: E402
from icer.qa_eval import NA, bench_of, score  # noqa: E402

PROMPT = """Answer using only the passages below, which are ordered by page.
Question: {question}
Checklist of aspects to address:
{aspects}
Passages:
{passages}

Return JSON with one entry per aspect: {{"aspect": i, "answer": ..., "value": ..., "unit": ..., "pages": [...]}},
and a field "final_answer" with the short final answer to the question: a number without units if the
question asks for a number, a list such as ["x", "y"] if it asks for several items, and a short phrase
otherwise. If the passages do not contain the information, set "final_answer" to "Not answerable"."""
SCHEMA = {'type': 'object', 'required': ['aspects', 'final_answer'], 'properties': {
    'aspects': {'type': 'array', 'items': {'type': 'object', 'required': ['aspect', 'answer'], 'properties': {
        'aspect': {'type': 'integer'}, 'answer': {'type': 'string'}, 'value': {'type': 'string'}, 'unit': {'type': 'string'},
        'pages': {'type': 'array', 'items': {'type': 'integer'}}}}},
    'final_answer': {'anyOf': [{'type': 'string'}, {'type': 'number'}, {'type': 'array', 'items': {'type': ['string', 'number']}}]}}}


def final_answer(text):
    """The final answer of a reader output: the field of the JSON object, or, when the text is not one JSON
    object (unconstrained retries often write one fragment per aspect), the value after the last
    "final_answer" key. Returns (answer, found)."""
    js = parse_json(text)
    if isinstance(js, dict) and 'final_answer' in js:
        return js['final_answer'], True
    keys = list(re.finditer(r'"final_answer"\s*:\s*', text or ''))
    if keys:
        try:
            return json.JSONDecoder().raw_decode(text, keys[-1].end())[0], True
        except ValueError:
            pass
    return NA, False


def load_sel(base, spec):
    path, method = spec.rsplit(':', 1)
    path = os.path.join(base, path)
    if path.endswith('.pkl'):
        d = pickle.load(open(path, 'rb'))
        return {rid: (v[method]['sel'], v[method].get('wcov', float('nan'))) for rid, v in d.items() if method in v}
    df = pd.read_csv(path, keep_default_na=False)
    df = df[df.method == method]
    return {r.rid: (str(r.sel).split(), float(r.wcov) if 'wcov' in df else float('nan')) for r in df.itertuples()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--sel', action='append', required=True, help='Name=relative/path:method')
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--max-tokens', type=int, default=1024)
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--tag', default='main')
    ap.add_argument('--retry', action='store_true')
    ap.add_argument('--retry-max-tokens', type=int, default=2048)
    a = ap.parse_args()
    O = a.out
    c = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    text_of, page_of = dict(zip(c.uid, c.text)), dict(zip(c.uid, c.page))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[reqs.corpus == a.corpus].set_index('rid')
    aspects = json.load(open(f'{O}/{a.aspects}'))
    llm = LLM(a.url, a.model)
    os.makedirs(f'{O}/cache', exist_ok=True)
    cpath = f'{O}/cache/reader_{a.model}.jsonl'
    cache = {}
    if os.path.exists(cpath):
        for line in open(cpath):
            j = json.loads(line)
            cache[j['key']] = j
    jobs = []
    for spec in a.sel:
        name, src = spec.split('=', 1)
        for rid, (sel, wcov) in load_sel(O, src).items():
            if rid not in reqs.index:
                continue
            r = reqs.loc[rid]
            asp = aspects.get(r.unit) or []
            sel = sorted(dict.fromkeys(sel), key=lambda u: (page_of[u], u))
            prompt = PROMPT.format(question=r.title, aspects='\n'.join(f'{i + 1}. {x["aspect"]}' for i, x in enumerate(asp)) or '1. (the question)',
                                   passages='\n'.join(f'[page {page_of[u] + 1}] {" ".join(text_of[u].split())}' for u in sel))
            jobs.append((name, rid, wcov, prompt))

    def ask(key, prompt, max_tokens, new, schema):
        if key in cache:
            return cache[key]
        res = llm.chat(prompt, temperature=0.0, max_tokens=max_tokens, schema=schema)
        hit = dict(key=key, text=res['text'], ptok=res['prompt_tokens'], ctok=res['completion_tokens'], lat=res['latency'])
        new.append(hit)
        return hit

    def run(job):
        name, rid, wcov, prompt = job
        new = []
        hit = ask(hashlib.sha1(prompt.encode()).hexdigest(), prompt, a.max_tokens, new, SCHEMA)
        retried = False
        if a.retry and hit['ctok'] >= a.max_tokens and not parse_json(hit['text']):
            hit = ask(hashlib.sha1((prompt + '\x00free').encode()).hexdigest(), prompt, a.retry_max_tokens, new, None)
            retried = True
        return job, hit | {'retried': retried}, new

    import threading
    lock = threading.Lock()
    fcache = open(cpath, 'a')

    def run_and_cache(job):  # append every new answer at once, so an interrupted run loses nothing
        job, hit, new = run(job)
        with lock:
            for h in new:
                if h['text']:
                    fcache.write(json.dumps(h) + '\n')
            fcache.flush()
        return job, hit, new

    with ThreadPoolExecutor(a.workers) as ex:
        outs = list(ex.map(run_and_cache, jobs))
    fcache.close()
    rows = []
    if True:
        for (name, rid, wcov, _), hit, new in outs:
            pred, found = final_answer(hit['text'])
            if isinstance(pred, list):
                pred = json.dumps(pred)
            pred = str(pred).strip() or NA
            r = reqs.loc[rid]
            fmt = r.answer_format if r.answer != NA else 'None'
            rows.append(dict(rid=rid, method=name, pred=pred, answer=r.answer, fmt=fmt, n_ev=int(r.n_gold), wcov=wcov,
                             score=score(r.answer, pred, fmt, bench_of(a.corpus)), ptok=hit['ptok'], ctok=hit['ctok'], parsed=found,
                             retried=hit['retried']))
    df = pd.DataFrame(rows)
    os.makedirs(f'{O}/results', exist_ok=True)
    df.to_csv(f'{O}/results/{a.corpus}_reader_{a.tag}.csv', index=False)
    print(df.groupby('method')[['score', 'parsed', 'retried', 'ptok', 'ctok']].mean().round(3).to_string())


if __name__ == '__main__':
    main()
