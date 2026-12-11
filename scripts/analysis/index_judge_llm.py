"""Second judge of the index-detector audit (index_audit.py): an LLM of another model family labels every sampled
page as index, partial or no from the log-probabilities of its first answer token.

Usage: python -I scripts/analysis/index_judge_llm.py AUDIT_DIR --tokenizer MODEL_DIR --url http://localhost:8000[,...] [--model qwen35]
       [--pages census.parquet --out labels_census_llm.json]
Reads AUDIT_DIR/pages.parquet (index_audit.py; --pages: another page table with id and text, e.g. the census of all
unflagged pages) and writes AUDIT_DIR/labels_llm.json ([{"id", "label", "p"}]; --out: another file name).
"""
import argparse
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

SYSTEM = ('You check pages of corporate sustainability reports. A content index is a table or list that maps '
          'reporting-framework disclosures (identifiers such as GRI 2-1, GRI 305-1, ESRS E1-6, ESRS 2 BP-1, SASB or TCFD '
          'items, WEF metrics, ESRS datapoints, or only their titles) to the page numbers, sections or other locations '
          'where they are reported. Body text that mentions disclosure identifiers, data tables without locations, '
          'glossaries and the report\'s own table of contents are not content indices.')
QUESTION = ('Is this page a content index? Answer with one word: Index if the page is mostly a content index, Partial '
            'if it holds part of one next to other substantial content, No otherwise.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('audit')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--url', default='http://localhost:8000')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--pages', default='pages.parquet')
    ap.add_argument('--out', default='labels_llm.json')
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    s = pd.read_parquet(f'{a.audit}/{a.pages}')
    prompts = [tok.apply_chat_template([{'role': 'system', 'content': SYSTEM},
                                        {'role': 'user', 'content': f'Page:\n"""\n{t[:6000]}\n"""\n\n{QUESTION}'}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for t in s.text]
    urls = [u.rstrip('/') for u in a.url.split(',')]

    def ask(i):
        body = dict(model=a.model, prompt=prompts[i:i + 32], max_tokens=1, temperature=0.0, logprobs=20)
        req = urllib.request.Request(f'{urls[(i // 32) % len(urls)]}/v1/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        return i, json.loads(urllib.request.urlopen(req, timeout=1800).read())

    out = []
    with ThreadPoolExecutor(2 * len(urls)) as ex:
        res = sorted(ex.map(ask, range(0, len(prompts), 32)), key=lambda x: x[0])
    for i, r in res:
        for ch in sorted(r['choices'], key=lambda c: c['index']):
            p = {'index': 0.0, 'partial': 0.0, 'no': 0.0}
            for t, lp in ((ch.get('logprobs') or {}).get('top_logprobs') or [{}])[0].items():
                t = t.strip().lower()
                k = 'index' if t.startswith('ind') else 'partial' if t.startswith('part') else 'no' if t.startswith('no') else None
                if k:
                    p[k] += math.exp(lp)
            z = sum(p.values()) or 1.0
            p = {k: v / z for k, v in p.items()}
            out.append(dict(id=s.id.iloc[i + ch['index']], label=max(p, key=p.get), p=p))
    json.dump(out, open(f'{a.audit}/{a.out}', 'w'), indent=0)
    print(pd.Series([x['label'] for x in out]).value_counts().to_dict())


if __name__ == '__main__':
    main()
