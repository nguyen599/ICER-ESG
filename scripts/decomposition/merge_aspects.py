"""Merge the three decomposition samples of each unit (Section 4.1).

Aspects of different samples whose descriptions have cosine similarity > 0.85 (BGE-M3) are
merged greedily; a merged aspect is kept if it occurs in at least two samples, with averaged
importance, the first description and the union of search terms (at most 6). If fewer than three
survive, the aspects of the first sample are used. At most m aspects (by weight) are kept.
Weights w_a are normalized importances.
Usage: python -I scripts/decomposition/merge_aspects.py OUT --raw decomp_raw_qwen35_std.jsonl --seed 0 --dst aspects_qwen35_std_s0.json
       [--m 7] [--bge PATH] [--sim 0.85] [--device cpu]
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.encoders import Dense  # noqa: E402


def valid(a):
    return isinstance(a, dict) and isinstance(a.get('aspect'), str) and a['aspect'].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--raw', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--m', type=int, default=7)
    ap.add_argument('--sim', type=float, default=0.85)
    ap.add_argument('--bge', default='BAAI/bge-m3')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--samples', type=int, default=3)
    a = ap.parse_args()
    S = defaultdict(dict)
    for line in open(f'{a.out}/{a.raw}'):
        j = json.loads(line)
        if j['seed'] == a.seed and j['sample'] < a.samples and isinstance(j['aspects'], list):
            S[j['unit']][j['sample']] = [x for x in j['aspects'] if valid(x)]
    texts = sorted({x['aspect'] for u in S.values() for s in u.values() for x in s})
    enc = Dense(a.bge, device=a.device, max_len=128)
    E = dict(zip(texts, enc.encode(texts, batch_tokens=8192).astype(np.float32)))
    res, stats = {}, defaultdict(int)
    for unit, samp in S.items():
        keys = sorted(samp)
        if not keys:
            continue
        clusters = []  # each: list of (sample, aspect)
        for k in keys:
            for x in samp[k]:
                v = E[x['aspect']]
                best, bs = None, a.sim
                for c in clusters:
                    if any(s == k for s, _ in c):
                        continue  # one aspect per sample in a cluster
                    sim = float(np.mean([v @ E[y['aspect']] for _, y in c]))
                    if sim > bs:
                        best, bs = c, sim
                if best is None:
                    clusters.append([(k, x)])
                else:
                    best.append((k, x))
        need = 2 if len(keys) >= 2 else 1
        kept = [c for c in clusters if len({s for s, _ in c}) >= need]
        if len(kept) < 3:
            kept = [[(keys[0], x)] for x in samp[keys[0]]]
            stats['fallback_first_sample'] += 1
        out = []
        for c in kept:
            imp = float(np.mean([float(y.get('importance', 2)) for _, y in c]))
            terms = list(dict.fromkeys(t for _, y in c for t in (y.get('terms') or []) if isinstance(t, str)))[:6]
            types = [y.get('type', 'narrative') for _, y in c]
            out.append(dict(aspect=c[0][1]['aspect'].strip(), type=max(set(types), key=types.count), terms=terms,
                            importance=imp, support=len({s for s, _ in c})))
        out = sorted(out, key=lambda x: -x['importance'])[:a.m]
        z = sum(x['importance'] for x in out)
        for x in out:
            x['w'] = x['importance'] / z
        res[unit] = out
        stats['units'] += 1
        stats['aspects'] += len(out)
    json.dump(res, open(f'{a.out}/{a.dst}', 'w'), indent=1, ensure_ascii=False)
    print(dict(stats), 'mean aspects', round(stats['aspects'] / max(1, stats['units']), 2))


if __name__ == '__main__':
    main()
