"""Indicator decomposition (Section 4.1): sample the LLM three times per decomposition unit.

A unit is a standard text (key in standards.json, optionally with a GRI 3-3 topic) or, for
requirements without a standard text, the identifier and title. --mode title decomposes every
requirement from its title alone (the SetR/GeoRAG setting used in the ablation).
Output: one JSON line per (unit, sample) with the parsed aspects and token counts; existing lines
are skipped, so the script can be resumed.
Usage: python -I scripts/decomposition/decompose.py OUT_DIR --model qwen35 --url http://localhost:8000 [--mode std|title]
       [--seeds 0] [--samples 3] [--units-from query_map.csv]
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.llm_client import LLM, parse_json  # noqa: E402

PROMPT = """You are an expert in sustainability reporting standards.
Requirement: {identifier} {title}
Text of the standard:
{standard_text}

Split the requirement into the separate pieces of information that a
report must contain to satisfy it. Return 3 to 7 aspects as a JSON list.
For each aspect give:
  "aspect": one sentence describing the information,
  "type": "quantitative", "narrative" or "table",
  "terms": up to 6 search terms or synonyms that a report might use,
  "importance": 1 (minor), 2 (normal) or 3 (central to the requirement).
Do not invent elements that the text does not ask for. Return JSON only."""
NO_TEXT = '(No standard text is available; use the identifier and title.)'
SCHEMA = {'type': 'array', 'minItems': 3, 'maxItems': 7, 'items': {
    'type': 'object', 'required': ['aspect', 'type', 'terms', 'importance'], 'additionalProperties': False,
    'properties': {'aspect': {'type': 'string'}, 'type': {'enum': ['quantitative', 'narrative', 'table']},
                   'terms': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 6},
                   'importance': {'enum': [1, 2, 3]}}}}


def units(out, mode):
    qm = pd.read_csv(f'{out}/query_map.csv', keep_default_na=False)
    std = json.load(open(f'{out}/standards.json'))
    res = {}
    for r in qm.itertuples():
        if mode == 'title' or not r.std_key:
            u = f'TITLE|{r.standard_id}|{r.title}'
            res[u] = dict(identifier=str(r.standard_id), title=r.title, standard_text=NO_TEXT)
        else:
            u = f'{r.std_key}|{r.topic}'
            ident = r.std_key.split('@')[0]
            title = f'(material topic: {r.topic})' if r.topic else ''
            res[u] = dict(identifier=ident, title=title, standard_text=std[r.std_key]['text'])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--mode', default='std', choices=['std', 'title'])
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--samples', type=int, default=3)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--units-json', default='', help='external units: unit -> {identifier, title, standard_text}')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    U = json.load(open(a.units_json)) if a.units_json else units(a.out, a.mode)
    path = f'{a.out}/decomp_raw_{a.model}_{a.tag or a.mode}.jsonl'
    done = set()
    if os.path.exists(path):
        for line in open(path):
            j = json.loads(line)
            done.add((j['unit'], j['seed'], j['sample']))
    jobs = [(u, s, k) for u in U for s in map(int, a.seeds.split(',')) for k in range(a.samples) if (u, s, k) not in done]
    print(f'{len(U)} units, {len(jobs)} calls to make', flush=True)
    llm = LLM(a.url, a.model)
    B = 256
    for i in range(0, len(jobs), B):
        batch = jobs[i:i + B]
        prompts = [PROMPT.format(**U[u]) for u, _, _ in batch]
        outs = []
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            outs = list(ex.map(lambda x: llm.chat(x[0], temperature=0.7, max_tokens=1200, schema=SCHEMA,
                                                  seed=1000 * x[1][1] + x[1][2]), zip(prompts, batch)))
        with open(path, 'a') as f:
            for (u, s, k), o in zip(batch, outs):
                asp = parse_json(o['text'])
                f.write(json.dumps(dict(unit=u, seed=s, sample=k, aspects=asp if isinstance(asp, list) else None,
                                        prompt_tokens=o['prompt_tokens'], completion_tokens=o['completion_tokens'],
                                        latency=round(o['latency'], 2), error=o.get('error'))) + '\n')
        print(f'{i + len(batch)}/{len(jobs)}', flush=True)


if __name__ == '__main__':
    main()
