"""Recall audit of the content-index detector (Section 5.1, Supplementary Section S7): how many index pages the rule misses.

The rule flags 32 TEST-GRI and 66 TEST-ESRS pages; a check of 40 flagged pages gave its precision. To estimate its
recall, this script draws the unflagged pages that come closest to the rule (stratum 'near': at least --min-id
identifiers) and a random sample of the other unflagged pages (stratum 'random', --n-random per split, seed 0), and
writes them for judgment. Page text stays in AUDIT_DIR, which must not be published (ESG-CID licence).

Step 1: python -I scripts/analysis/index_audit.py OUT AUDIT_DIR            -> AUDIT_DIR/pages.parquet, AUDIT_DIR/batch_{i}.json
Step 2: judges write AUDIT_DIR/labels_{i}.json: [{"id": ..., "label": "index" | "partial" | "no"}], where index is a
        table or list that maps disclosure identifiers or titles to page numbers or locations, partial a page that
        holds part of such a table next to other content.
Step 3: python -I scripts/analysis/index_audit.py OUT AUDIT_DIR --labels   -> per stratum and split the index pages found, the
        estimated number of missed index pages (near: counted; random: rate times stratum size, with a 95%
        Clopper-Pearson upper bound), the implied recall of the rule, and for every missed index page the number of
        test requirements that have it as a gold page (the requirements a missed index page could make easier).
Census (all unflagged pages instead of a sample):
Step 4: python -I scripts/analysis/index_audit.py OUT AUDIT_DIR --census   -> AUDIT_DIR/census.parquet (id c00000..., all unflagged
        test pages); index_judge_llm.py AUDIT_DIR --pages census.parquet --out labels_census_llm.json screens them.
Step 5: python -I scripts/analysis/index_audit.py OUT AUDIT_DIR --census-verify [--screen 0.3] -> AUDIT_DIR/verify_{i}.json, the
        screened pages that no judge has labelled yet, for the judges (labels to verify_labels_{i}.json).
Step 6: python -I scripts/analysis/index_audit.py OUT AUDIT_DIR --census-labels [--screen 0.3] -> the screen's recall on the judged
        sample, the index pages found per split, and AUDIT_DIR/missed_index_pages.csv (report, page) of all index
        or partial pages, for run_select.py --exclude-pages.
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.esgcid_common import HEAD_RE, ID_RE, INDEX_KW  # noqa: E402

SPLITS = ['test_gri', 'test_esrs']


def page_table(out_dir):
    out = []
    for c in SPLITS:
        d = pd.read_parquet(f'{out_dir}/corpus/{c}.parquet').sort_values('uid')
        flagged = d.groupby(['report', 'page']).is_index.any()
        pg = d.groupby(['report', 'page']).text.apply(' '.join).reset_index()
        pg['split'] = c
        pg['flagged'] = [flagged[(r, p)] for r, p in zip(pg.report, pg.page)]
        out.append(pg)
    pg = pd.concat(out, ignore_index=True)
    pg['n_id'] = pg.text.apply(lambda t: len(ID_RE.findall(t)))
    pg['density'] = pg.n_id / (pg.text.str.len().clip(lower=1) / 1000)
    pg['kw'] = pg.text.str.contains(INDEX_KW)
    pg['n_head'] = pg.text.apply(lambda t: len(HEAD_RE.findall(t)))
    return pg


def clopper_pearson_upper(k, n, level=0.95):
    from scipy.stats import beta
    return 1.0 if k == n else float(beta.ppf(level, k + 1, n - k))


def census(a, un):
    if a.census:
        c = un.reset_index(drop=True).copy()
        c['id'] = [f'c{i:05d}' for i in range(len(c))]
        c.to_parquet(f'{a.audit}/census.parquet', index=False)
        print(c.groupby('split').size().to_string(), '\n', len(c), 'unflagged pages')
        return
    c = pd.read_parquet(f'{a.audit}/census.parquet')
    q = {x['id']: x['p']['index'] + x['p']['partial'] for x in json.load(open(f'{a.audit}/labels_census_llm.json'))}
    c['p_idx'] = c.id.map(q)
    s = pd.read_parquet(f'{a.audit}/pages.parquet').drop(columns='text')
    lab = {}
    for f in sorted(glob.glob(f'{a.audit}/{a.label_glob}')):
        lab.update({x['id']: x['label'] for x in json.load(open(f))})
    s['label'] = s.id.map(lab)
    c = c.merge(s[['report', 'page', 'label']], on=['report', 'page'], how='left')  # labels of the audit sample
    c['label_sample'] = c.label
    vl = {}
    for f in sorted(glob.glob(f'{a.audit}/verify_labels_*.json')):
        vl.update({x['id']: x['label'] for x in json.load(open(f))})
    c['label'] = c.label.fillna(c.id.map(vl))
    scr = c.p_idx >= a.screen
    if a.census_verify:
        todo = c[scr & c.label.isna()].sample(frac=1, random_state=0)
        for i in range(0, len(todo), a.batch):
            items = [dict(id=r.id, report=r.report, page=int(r.page), text=r.text[:6000]) for r in todo.iloc[i:i + a.batch].itertuples()]
            json.dump(items, open(f'{a.audit}/verify_{i // a.batch}.json', 'w'), indent=0)
        print(f'{int(scr.sum())} pages pass the screen; {len(todo)} not yet judged, in {-(-len(todo) // a.batch)} batches')
        return
    pos = c.label.isin(['index', 'partial'])
    jj = c[c.label_sample.isin(['index', 'partial'])]  # the screen's recall on the audit sample, not on its own picks
    print(f'screen p >= {a.screen}: {int(scr.sum())} of {len(c)} pages; recall on judged index pages '
          f'{int((jj.p_idx >= a.screen).sum())} of {len(jj)}; unjudged pages that pass the screen: '
          f'{int((scr & c.label.isna()).sum())}')
    for sp, g in c.groupby('split'):
        print(f'== {sp}: {int(pos[g.index].sum())} index or partial pages among the unflagged '
              f'({int((g.label == "index").sum())} index)')
    c[pos][['report', 'page']].drop_duplicates().to_csv(f'{a.audit}/missed_index_pages.csv', index=False)
    print(int(pos.sum()), 'pages written to missed_index_pages.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('audit')
    ap.add_argument('--min-id', type=int, default=5)
    ap.add_argument('--n-random', type=int, default=100)
    ap.add_argument('--batch', type=int, default=40)
    ap.add_argument('--labels', action='store_true')
    ap.add_argument('--census', action='store_true')
    ap.add_argument('--census-verify', action='store_true')
    ap.add_argument('--census-labels', action='store_true')
    ap.add_argument('--screen', type=float, default=0.3, help='threshold on p(index) + p(partial) of the LLM screen')
    ap.add_argument('--label-glob', default='labels_v2_*.json', help='label files of one judge (index_judge_llm.py: labels_llm.json)')
    a = ap.parse_args()
    pg = page_table(a.out)
    un = pg[~pg.flagged]
    if a.census or a.census_verify or a.census_labels:
        return census(a, un)
    if not a.labels:
        near = un[un.n_id >= a.min_id].assign(stratum='near')
        rest = un[un.n_id < a.min_id]
        rnd = pd.concat([g.sample(min(a.n_random, len(g)), random_state=0) for _, g in rest.groupby('split')]).assign(stratum='random')
        s = pd.concat([near, rnd]).sample(frac=1, random_state=0).reset_index(drop=True)  # judges do not see the stratum
        s['id'] = [f'p{i:04d}' for i in range(len(s))]
        os.makedirs(a.audit, exist_ok=True)
        s.to_parquet(f'{a.audit}/pages.parquet', index=False)
        for i in range(0, len(s), a.batch):
            items = [dict(id=r.id, report=r.report, page=int(r.page), text=r.text[:6000]) for r in s.iloc[i:i + a.batch].itertuples()]
            json.dump(items, open(f'{a.audit}/batch_{i // a.batch}.json', 'w'), indent=0)
        print(s.groupby(['split', 'stratum']).size().to_string(), '\n', len(s), 'pages in', -(-len(s) // a.batch), 'batches')
        return
    s = pd.read_parquet(f'{a.audit}/pages.parquet')
    lab = {}
    for f in sorted(glob.glob(f'{a.audit}/{a.label_glob}')):
        lab.update({x['id']: x['label'] for x in json.load(open(f))})
    s['label'] = s.id.map(lab)
    print(f'{s.label.notna().sum()} of {len(s)} pages judged')
    reqs = pd.read_parquet(f'{a.out}/reqs.parquet')
    for c in SPLITS:
        u, f = un[un.split == c], pg[(pg.split == c) & pg.flagged]
        x = s[s.split == c]
        nr = x[x.stratum == 'near']
        rr = x[x.stratum == 'random']
        pos = lambda d: int(d.label.isin(['index', 'partial']).sum())  # noqa: E731
        n_rest = int((u.n_id < a.min_id).sum())
        k, n = pos(rr), len(rr)
        est = pos(nr) + n_rest * k / max(1, n)
        up = pos(nr) + n_rest * clopper_pearson_upper(k, n)
        print(f'== {c}: {len(f)} flagged pages, {len(u)} unflagged; near ({len(nr)} pages, all judged): {pos(nr)} index '
              f'or partial ({int((nr.label == "index").sum())} index); random ({n} of {n_rest}): {k}; estimated missed '
              f'{est:.1f} (95% upper bound {up:.1f}); recall of the rule {len(f) / (len(f) + est):.3f} '
              f'(lower bound {len(f) / (len(f) + up):.3f})')
        miss = x[x.label.isin(['index', 'partial'])]
        rq = reqs[(reqs.corpus == c) & ~reqs.index_only]
        n_aff = 0
        for r in miss.itertuples():
            g = rq[rq.report == r.report]
            hit = sum(r.page in set(map(int, str(gp).split())) for gp in g.gold_pages)
            n_aff += hit
            print(f'   missed {r.label} page ({r.stratum}, {r.n_id} identifiers): gold page of {hit} requirements')
        print(f'   requirements with a missed index page among their gold pages: {n_aff} of {len(rq)}')


if __name__ == '__main__':
    main()
