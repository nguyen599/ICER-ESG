"""Map every evaluated ESG-CID requirement to its standard text x(q) (built by build_standards.py).

GRI disclosures that exist in several versions (303, 306, 403; 102/103 vs 2/3) are resolved by the
word overlap between the query title and the disclosure heading, then by the report year.
GRI 3-3 entries with a topic suffix ('3-3_Own_personnel') map to GRI 3-3 with that topic.
Requirements with no standard text (entity-specific, sector supplements) get an empty key and are
decomposed from their title.
Usage: python -I scripts/data/map_queries.py DATA_DIR OUT_DIR [--train-rest]   (needs OUT_DIR/eval_queries.csv, standards.json
       and OUT_DIR/tune_reports.csv)
--train-rest: map the requirements of the 50 training reports outside the tuning split instead (ICER-D training data)
and write OUT_DIR/query_map_train_rest.csv. The column resolved_by records how the standard key was chosen: esrs,
single (one version), title (word overlap), year (report year), or none (no standard text).
"""
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import load_queries  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
TRAIN_REST = '--train-rest' in sys.argv[3:]
std = json.load(open(f'{OUT}/standards.json'))
ev = pd.read_csv(f'{OUT}/eval_queries.csv')
tune = set(pd.read_csv(f'{OUT}/tune_reports.csv').report)
if TRAIN_REST:
    ev = ev[(ev.split == 'train') & ~ev.report.isin(tune)].copy()
else:
    ev = ev[ev.split.isin(['test_gri', 'test_esrs', 'dev']) | ((ev.split == 'train') & ev.report.isin(tune))].copy()
titles = pd.concat([load_queries(D, sp).assign(split=sp) for sp in ['train', 'dev', 'test_gri', 'test_esrs']])
ev = ev.merge(titles[['query_id', 'query_text']].drop_duplicates('query_id'), on='query_id', how='left')
ev['query_text'] = ev.query_text.fillna('')
STOPW = set('the of and in a an to for by on or with its from as at be is are that'.split())


def words(s):
    return {w for w in re.findall(r'[a-z]+', s.lower()) if w not in STOPW and len(w) > 2}


def heading(key):
    return std[key]['text'][:160]


HOW = {}  # how the last resolve() call chose its key


def resolve(sid, title, year):
    HOW['by'] = 'none'
    s = re.sub(r'\s+', ' ', str(sid)).strip()
    if not s or s == 'nan':
        return '', ''
    m = re.match(r'(?i)^(?:ESRS\s*)?([ESG]\d)[\s\-_]*((?:GOV|SBM|IRO)-\d)\b', s)
    if m:
        k = f'ESRS {m.group(1).upper()} {m.group(2).upper()}'
        HOW['by'] = 'esrs' if k in std else 'none'
        return (k if k in std else ''), ''
    m = re.match(r'(?i)^(?:ESRS\s*)?(?:2\s*)?((?:BP|GOV|SBM|IRO)-\d|MDR-[PATM])\b', s)
    if m:
        k = f'ESRS 2 {m.group(1).upper()}'
        HOW['by'] = 'esrs' if k in std else 'none'
        return (k if k in std else ''), ''
    m = re.match(r'(?i)^(?:ESRS\s*)?([ESG]\d)-(\d{1,2})\b', s)
    if m:
        k = f'ESRS {m.group(1).upper()}-{int(m.group(2))}'
        HOW['by'] = 'esrs' if k in std else 'none'
        return (k if k in std else ''), ''
    m = re.match(r'(?i)^(?:GRI\s*)?(\d{1,3})-0?(\d{1,2})(.*)$', s)
    if m:
        did = f'{int(m.group(1))}-{int(m.group(2))}'
        rest = m.group(3)
        topic = ''
        if did == '3-3' and rest.startswith('_'):
            topic = rest.strip('_').replace('_', ' ')
        cands = sorted(k for k in std if k.split('@')[0] == f'GRI {did}')
        if not cands:
            return '', topic
        if len(cands) == 1:
            HOW['by'] = 'single'
            return cands[0], topic
        tw = words(title + ' ' + rest)
        if tw:
            sc = [(len(tw & words(heading(k))) / len(tw), k) for k in cands]
            best = max(sc)
            if best[0] >= 0.5 and sum(x[0] == best[0] for x in sc) == 1:
                HOW['by'] = 'title'
                return best[1], topic
        HOW['by'] = 'year'
        yrs = [(int(k.split('@')[1]), k) for k in cands]
        older = [x for x in yrs if x[0] <= year]
        return (max(older)[1] if older else min(yrs)[1]), topic
    return '', ''


rows = []
for r in ev.itertuples():
    year = int(re.search(r'_(\d{4})', r.report).group(1)) if re.search(r'_(\d{4})', r.report) else 2022
    key, topic = resolve(r.standard_id, r.query_text, year)
    rows.append(dict(split=r.split, query_id=r.query_id, report=r.report, standard_id=r.standard_id,
                     title=r.query_text, std_key=key, topic=topic, index_only=r.index_only, resolved_by=HOW['by']))
qm = pd.DataFrame(rows)
qm['unit'] = [(f'{k}|{t}' if k else f'TITLE|{sid}|{ti}') for k, t, sid, ti in
              zip(qm.std_key, qm.topic, qm.standard_id.astype(str), qm.title)]
qm.to_csv(f'{OUT}/query_map_train_rest.csv' if TRAIN_REST else f'{OUT}/query_map.csv', index=False)
qm['tune'] = qm.split.isin(['dev', 'train'])
groups = ([('train_rest', qm)] if TRAIN_REST else
          [('test_gri', qm[qm.split == 'test_gri']), ('test_esrs', qm[qm.split == 'test_esrs']), ('tune', qm[qm.tune])])
for name, g in groups:
    g = g[~g.index_only]
    print(f'{name}: {len(g)} requirements, {g.std_key.ne("").mean():.1%} with standard text, '
          f'{g.unit.nunique()} decomposition units, {g.std_key[g.std_key != ""].nunique()} distinct standard keys, '
          f'resolved by {g.resolved_by.value_counts().to_dict()}')
print('all units', qm.unit.nunique(), '| test-only distinct standard_id', qm[~qm.tune].standard_id.nunique())
print('unmapped examples:', qm[qm.std_key == ''].standard_id.astype(str).value_counts().head(25).to_dict())
