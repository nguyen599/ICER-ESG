"""Check the GRI version chosen by map_queries.py against the version that the report itself names (Supplementary Section S4).

GRI 303, 306 and 403 exist in two versions; map_queries.py resolves them by title overlap or report year. Many reports
name the version they apply ("GRI 303: Water and Effluents 2018"). For every requirement resolved that way, we
collect the years that the report's chunks name after "GRI <number>: <title>" and count how often the mapped version
is the one named.

Usage: python -I scripts/analysis/version_check.py OUT [--map query_map.csv] [--corpora tune test_gri]
OUT holds the query map (map_queries.py, with the column resolved_by) and corpus/<name>.parquet.
"""
import argparse
import re

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--map', default='query_map.csv')
    ap.add_argument('--corpora', nargs='+', default=['tune', 'test_gri'])
    a = ap.parse_args()
    qm = pd.read_csv(f'{a.out}/{a.map}', keep_default_na=False)
    qm = qm[qm.resolved_by.isin(['title', 'year'])]
    text = {}
    for c in a.corpora:
        d = pd.read_parquet(f'{a.out}/corpus/{c}.parquet')
        text.update(d.groupby('report').text.apply(' '.join).to_dict())
    rows = []
    for r in qm.itertuples():
        num = r.std_key.split(' ')[1].split('-')[0]
        pat = re.compile(rf'GRI\s*{num}\s*[:\-–]?\s*[A-Za-z][A-Za-z ,&\-]{{2,60}}?\s(20[12][0-9])')
        named = {int(m.group(1)) for m in pat.finditer(text.get(r.report, ''))}
        rows.append(dict(num=num, by=r.resolved_by, ver=int(r.std_key.split('@')[1]), named=len(named) > 0,
                         agree=int(r.std_key.split('@')[1]) in named))
    D = pd.DataFrame(rows)
    print(f'{len(D)} requirements with two GRI versions ({D.by.value_counts().to_dict()}); the report names a version '
          f'for {int(D.named.sum())}; the mapped version is the named one for {int(D.agree.sum())}')
    print(D.groupby('num').agg(n=('ver', 'size'), named=('named', 'sum'), agree=('agree', 'sum')).to_string())


if __name__ == '__main__':
    main()
