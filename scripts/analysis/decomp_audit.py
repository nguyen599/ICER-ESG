"""Audit of the indicator decompositions (Section 6.5): two judges of different model families check a sample of
decompositions against the standard text they come from.

  sample:  python -I scripts/analysis/decomp_audit.py sample OUT AUD [--n-gri 30 --n-esrs 30 --seed 0 --batch 10]
           draws decomposition units of the test splits that have a standard text (stratified: GRI 2/3, GRI topic
           standards, ESRS 2, topical ESRS), writes AUD/units.json and AUD/batches/bNN.md for a judge that reads files.
           AUD holds the standard texts: do not publish it.
  judge:   python -I scripts/analysis/decomp_audit.py judge AUD --url http://localhost:8000[,...] [--model gemma4] [--out labels_llm.json]
           has an LLM served by vLLM (OpenAI-compatible API, JSON-schema output, temperature 0) judge every unit.
  summary: python -I scripts/analysis/decomp_audit.py summary AUD --labels labels_claude.json labels_llm.json
           per judge and framework, as means over units of the per-unit shares: completeness (share of required
           elements that some aspect covers), share of aspects supported by the text, duplicates and aspects that
           bundle several elements, plausible weights;
           agreement of the judges on the aspect labels (Cohen's kappa) and on unit completeness (Spearman).

Labels (one JSON object per unit, the same for both judges):
  {"unit": "U01", "elements": [{"id": "E1", "element": "...", "covered": "yes|partly|no", "by": ["A2"]}],
   "aspects": [{"id": "A1", "support": "supported|partly|unsupported", "duplicate_of": "", "bundles": false}],
   "weights_plausible": "yes|no"}
"""
import argparse
import glob
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

GUIDE = """You check how a disclosure requirement of a sustainability reporting standard (GRI or ESRS) was split into
aspects for evidence retrieval. You get the requirement's text from the standard and the aspects that an LLM derived
from it (each with a description, an evidence type and an importance from 1 to 3).

1. Elements: list the distinct items that the text requires the organization to disclose. Each lettered or numbered
   item of a requirement is one element; split an item into two only if it asks for clearly different information.
   Count only what the organization shall report: not the objective of the requirement, definitions, guidance,
   examples or items that the text marks as voluntary ("may"). For GRI 3-3 the topic is given; the elements are
   those of GRI 3-3 for that topic.
2. For each element, covered: yes if some aspect asks for it, partly if an aspect touches it but leaves out a key
   part, no if no aspect asks for it; by: the ids of the aspects that cover it.
3. For each aspect, support: supported if it asks for something that the text requires, partly if it is in the text
   but its scope is changed (broader, narrower or mixed with something not required), unsupported if it asks for
   something that the text does not require. duplicate_of: the id of an earlier aspect that asks for the same
   information, else empty. bundles: true if it combines two or more elements that ask for different information.
4. weights_plausible: yes unless an element that is central to the requirement gets a lower importance than a
   peripheral one.
Judge only from the text given; do not assume content from other requirements."""

SCHEMA = {
    'type': 'object',
    'properties': {
        'elements': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'id': {'type': 'string'}, 'element': {'type': 'string'},
            'covered': {'type': 'string', 'enum': ['yes', 'partly', 'no']},
            'by': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['id', 'element', 'covered', 'by']}},
        'aspects': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'id': {'type': 'string'}, 'support': {'type': 'string', 'enum': ['supported', 'partly', 'unsupported']},
            'duplicate_of': {'type': 'string'}, 'bundles': {'type': 'boolean'}},
            'required': ['id', 'support', 'duplicate_of', 'bundles']}},
        'weights_plausible': {'type': 'string', 'enum': ['yes', 'no']}},
    'required': ['elements', 'aspects', 'weights_plausible'],
}


def framework(key):
    if key.startswith('ESRS 2'):
        return 'ESRS 2'
    if key.startswith('ESRS'):
        return 'ESRS topical'
    n = int(re.match(r'GRI (\d+)-', key).group(1))
    return 'GRI 2/3' if n in (2, 3, 102, 103) else 'GRI topic'


def unit_text(u):
    a = '\n'.join(f'- {x["id"]} (importance {x["importance"]}, {x["type"]}): {x["aspect"]}' for x in u['aspects'])
    topic = f'\nMaterial topic: {u["topic"]}' if u['topic'] else ''
    return f'Requirement: {u["key"]}{topic}\n\nStandard text:\n{u["text"]}\n\nAspects:\n{a}'


def sample(a):
    reqs = pd.read_parquet(f'{a.out}/reqs.parquet')
    std = json.load(open(f'{a.out}/standards.json'))
    A = json.load(open(f'{a.out}/{a.aspects}'))
    t = reqs[reqs.corpus.isin(['test_gri', 'test_esrs']) & reqs.std_key.fillna('').isin(set(std))]
    units = t.drop_duplicates('unit')[['unit', 'std_key', 'corpus']]
    units = units[units.unit.map(lambda u: bool(A.get(u)))].copy()
    units['fw'] = units.std_key.map(framework)
    rng = np.random.default_rng(a.seed)
    pick = []
    for corpus, n in [('test_gri', a.n_gri), ('test_esrs', a.n_esrs)]:
        g = units[units.corpus == corpus]
        share = g.fw.value_counts(normalize=True)
        alloc = {f: int(round(n * s)) for f, s in share.items()}
        alloc[share.index[0]] += n - sum(alloc.values())
        for f, k in alloc.items():
            h = g[g.fw == f].sort_values('unit')
            pick += h.iloc[rng.choice(len(h), min(k, len(h)), replace=False)].to_dict('records')
    rng.shuffle(pick)
    out = []
    for i, r in enumerate(pick):
        asp = [dict(id=f'A{j + 1}', aspect=x['aspect'], type=x.get('type', ''), importance=int(x.get('importance', 2)))
               for j, x in enumerate(A[r['unit']])]
        out.append(dict(id=f'U{i + 1:02d}', unit=r['unit'], key=r['std_key'], fw=r['fw'], topic=r['unit'].split('|', 1)[1],
                        text=std[r['std_key']]['text'], aspects=asp))
    os.makedirs(f'{a.aud}/batches', exist_ok=True)
    json.dump(out, open(f'{a.aud}/units.json', 'w'), indent=1)
    for b in range(0, len(out), a.batch):
        with open(f'{a.aud}/batches/b{b // a.batch + 1:02d}.md', 'w') as f:
            for u in out[b:b + a.batch]:
                f.write(f'## {u["id"]}\n\n{unit_text(u)}\n\n')
    print(len(out), 'units:', pd.Series([u['fw'] for u in out]).value_counts().to_dict(),
          'aspects', sum(len(u['aspects']) for u in out))


def judge(a):
    units = json.load(open(f'{a.aud}/units.json'))
    urls = a.url.split(',')

    def one(i):
        u = units[i]
        body = dict(model=a.model, temperature=0, max_tokens=3000,
                    messages=[{'role': 'system', 'content': GUIDE},
                              {'role': 'user', 'content': unit_text(u) + '\n\nAnswer with the JSON object.'}],
                    response_format={'type': 'json_schema', 'json_schema': {'name': 'audit', 'schema': SCHEMA}})
        req = urllib.request.Request(urls[i % len(urls)] + '/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        out = json.loads(urllib.request.urlopen(req, timeout=600).read())
        lab = json.loads(out['choices'][0]['message']['content'])
        lab['unit'] = u['id']
        return lab

    with ThreadPoolExecutor(a.workers) as ex:
        labs = list(ex.map(one, range(len(units))))
    json.dump(labs, open(f'{a.aud}/{a.out}', 'w'), indent=1)
    print(len(labs), 'units judged ->', a.out)


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    cats = sorted(set(x) | set(y))
    po = np.mean(x == y)
    pe = sum(np.mean(x == c) * np.mean(y == c) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def load(path):
    if path.endswith('.json') and os.path.exists(path):
        return {d['unit']: d for d in json.load(open(path))}
    labs = {}
    for f in sorted(glob.glob(path)):
        for d in json.load(open(f)):
            labs[d['unit']] = d
    return labs


def summary(a):
    units = {u['id']: u for u in json.load(open(f'{a.aud}/units.json'))}
    J = [(os.path.basename(p), load(p if os.path.isabs(p) or '*' in p else f'{a.aud}/{p}')) for p in a.labels]
    rows = []
    for name, L in J:
        for uid, u in units.items():
            d = L.get(uid)
            if d is None:
                continue
            el = d['elements']
            asp = {x['id']: x for x in d['aspects']}
            n_el = max(1, len(el))
            row = dict(judge=name, unit=uid, fw=u['fw'], std='GRI' if u['fw'].startswith('GRI') else 'ESRS',
                       n_el=len(el), n_asp=len(u['aspects']),
                       cov_yes=sum(e['covered'] == 'yes' for e in el) / n_el,
                       cov_any=sum(e['covered'] != 'no' for e in el) / n_el,
                       weights=d['weights_plausible'] == 'yes')
            sup = [asp.get(x['id'], {}).get('support', 'missing') for x in u['aspects']]
            row.update(sup_yes=np.mean([s == 'supported' for s in sup]), sup_any=np.mean([s != 'unsupported' for s in sup]),
                       dup=np.mean([bool(asp.get(x['id'], {}).get('duplicate_of')) for x in u['aspects']]),
                       bundles=np.mean([bool(asp.get(x['id'], {}).get('bundles')) for x in u['aspects']]), sup=sup)
            rows.append(row)
    D = pd.DataFrame(rows)
    cols = ['n_el', 'n_asp', 'cov_yes', 'cov_any', 'sup_yes', 'sup_any', 'dup', 'bundles', 'weights']
    for by in ['std', 'fw']:
        print(D.groupby(['judge', by])[cols].mean().round(3).to_string())
    print(D.groupby('judge')[cols].mean().round(3).to_string())
    if len(J) == 2:
        a_, b_ = (D[D.judge == J[0][0]].set_index('unit'), D[D.judge == J[1][0]].set_index('unit'))
        common = a_.index.intersection(b_.index)
        x = [s for u in common for s in a_.sup[u]]
        y = [s for u in common for s in b_.sup[u]]
        print(f'{len(common)} units in both; aspect support agreement {np.mean(np.array(x) == np.array(y)):.3f}, kappa '
              f'{kappa(x, y):.2f}; supported vs rest kappa '
              f'{kappa([s == "supported" for s in x], [s == "supported" for s in y]):.2f}')
        print('unit completeness (yes) Spearman',
              round(pd.Series(a_.cov_yes[common]).corr(pd.Series(b_.cov_yes[common]), method='spearman'), 2),
              '; elements per unit', round(a_.n_el[common].mean(), 1), round(b_.n_el[common].mean(), 1))
        both = np.mean([s == 'unsupported' and t == 'unsupported' for s, t in zip(x, y)])
        print(f'aspects unsupported by both judges {both:.3f}; by either {np.mean([s == "unsupported" or t == "unsupported" for s, t in zip(x, y)]):.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sample', 'judge', 'summary'])
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--aspects', default='aspects_qwen35_std_s0.json')
    ap.add_argument('--n-gri', type=int, default=30)
    ap.add_argument('--n-esrs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch', type=int, default=10)
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--model', default='gemma4')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='labels_llm.json')
    ap.add_argument('--labels', nargs='+', default=[])
    a = ap.parse_args()
    if a.cmd == 'sample':
        a.out, a.aud = a.paths
        sample(a)
    elif a.cmd == 'judge':
        a.aud = a.paths[0]
        judge(a)
    else:
        a.aud = a.paths[0]
        summary(a)


if __name__ == '__main__':
    main()
