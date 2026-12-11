"""When does the standard text help? Per-requirement difference in PCov between ICER with aspects decomposed from
the standard text and with aspects decomposed from the title (Section 6.2), split by features of the requirement.

Usage: python -I scripts/analysis/std_vs_title.py OUT --std GRI_STD.csv ESRS_STD.csv --title GRI_TITLE.csv ESRS_TITLE.csv
       [--aspects aspects_qwen35_std_s0.json] [--title-aspects aspects_qwen35_title_s0.json] [--method NAME]
OUT holds reqs.parquet, standards.json and the two aspect files; the csv files are the run_select results of the two
unit modes (results/esgcid/test_*_std_s0_main.csv, test_*_title_s0_main.csv).
Features: the framework (GRI 2016 general disclosures 102/103, GRI 2021 universal 2/3, GRI topic standards, ESRS 2,
topical ESRS); the length of the standard text; how much of the standard text the title already contains (share of
its content words that occur in the title); the share of standard-text aspects whose words are mostly absent from
the title (new aspects); whether the evidence is dispersed (delta >= 2). Each split gives the mean difference with a
bootstrap interval over reports.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval  # noqa: E402

STOP = set('the of and in a an to for by on or with its from as at be is are that this which shall should any all '
           'including such other their it has have been including undertaking organization organisation report '
           'reporting disclose disclosure disclosures information describe description'.split())


def words(s):
    return {w for w in re.findall(r'[a-z]{3,}', str(s).lower()) if w not in STOP}


def framework(key, sid):
    k = str(key)
    if k.startswith('ESRS 2'):
        return 'ESRS 2 (general)'
    if k.startswith('ESRS'):
        return 'ESRS topical'
    m = re.match(r'GRI (\d+)-', k)
    if not m:
        return 'no standard text'
    n = int(m.group(1))
    return 'GRI 102/103 (2016)' if n in (101, 102, 103) else 'GRI 2/3 (2021)' if n in (1, 2, 3) else 'GRI topic'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--std', nargs=2, required=True)
    ap.add_argument('--title', nargs=2, required=True)
    ap.add_argument('--aspects', default='aspects_qwen35_std_s0.json')
    ap.add_argument('--title-aspects', default='aspects_qwen35_title_s0.json')
    ap.add_argument('--method', default='icer0_l0.1_b0.5-0.25-0.25')
    a = ap.parse_args()
    reqs = pd.read_parquet(f'{a.out}/reqs.parquet').set_index('rid')
    std = json.load(open(f'{a.out}/standards.json'))
    A = json.load(open(f'{a.out}/{a.aspects}'))
    AT = json.load(open(f'{a.out}/{a.title_aspects}'))
    rows = []
    for sp, fs, ft in [('GRI', a.std[0], a.title[0]), ('ESRS', a.std[1], a.title[1])]:
        s = pd.read_csv(fs, usecols=['rid', 'method', 'pcov'])
        t = pd.read_csv(ft, usecols=['rid', 'method', 'pcov'])
        s = s[s.method == a.method].set_index('rid').pcov
        t = t[t.method == a.method].set_index('rid').pcov
        for rid in s.index.intersection(t.index):
            r = reqs.loc[rid]
            key = r.std_key if isinstance(r.std_key, str) else ''
            title = r.title or str(r.standard_id)
            tw = words(title)
            sw = words(std[key]['text']) if key in std else set()
            asp = A.get(r.unit) or []
            new = [len(words(x['aspect']) & tw) / max(1, len(words(x['aspect']))) < 0.3 for x in asp]
            rows.append(dict(rid=rid, split=sp, report=r.report, d=100 * (s[rid] - t[rid]), std_pcov=100 * s[rid],
                             framework=framework(key, r.standard_id), has_std=bool(key),
                             std_words=len(str(std[key]['text']).split()) if key in std else 0,
                             overlap=len(sw & tw) / len(sw) if sw else np.nan, new_share=np.mean(new) if new else np.nan,
                             n_asp=len(asp), n_asp_title=len(AT.get(f'TITLE|{r.standard_id}|{r.title}') or []),
                             dispersed=r.delta >= 2))
    D = pd.DataFrame(rows)
    print(f'{len(D)} requirements; {D.has_std.mean():.1%} with standard text; aspects per requirement '
          f'{D.n_asp.mean():.1f} (standard) and {D.n_asp_title.mean():.1f} (title)')

    def show(name, g):
        out = []
        for k, x in g:
            if len(x) < 10:
                continue
            mu, lo, hi = interval(x.d.to_numpy(), x.report.to_numpy())
            out.append(f'  {str(k):28s} n={len(x):4d}  {mu:+.1f} [{lo:+.1f}, {hi:+.1f}]')
        print(name)
        print('\n'.join(out))

    for sp, x in [('all', D)] + list(D.groupby('split')):
        print(f'== {sp}')
        show('overall', [('all', x)])
        show('framework', x.groupby('framework'))
        S = x[x.has_std]
        for f in ['std_words', 'overlap', 'new_share']:
            q = pd.qcut(S[f].rank(method='first'), 3, labels=['low', 'mid', 'high'])
            lims = S.groupby(q, observed=True)[f].agg(['min', 'max']).round(2)
            show(f'{f} terciles {lims.to_dict("index")}', S.groupby(q, observed=True))
        show('dispersed (delta >= 2)', x.groupby('dispersed'))


if __name__ == '__main__':
    main()
