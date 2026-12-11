"""Data of the forest plot of the main comparisons (Table S6 of the Supplementary Material): PCov difference with 95% intervals.

Usage: python -I scripts/analysis/forest_data.py RESULTS_DIR --budget-sel 'SEL_DIR/{corpus}_std_s0g_tokx3.csv'
       --budget-dedup 'LLM_DIR/{corpus}_budget_dedup.csv' --dst DIR
Ten chunks (RESULTS_DIR, the files of report_robustness.py): ICER and ICER-FT minus the strongest baselines on the
requirements shared by all methods, with a paired cluster bootstrap over reports and over companies (10,000
resamples, seed 0), as in report_robustness.py. Token budget B (the inputs of budget_table.py --exact): ICER
without re-retrieval (abl_tok_gain) minus the same baselines filled to B, with the bootstrap over reports.
Writes DIR/forest_gri.csv and DIR/forest_esrs.csv: y (row position), label, est, lo_r, hi_r (reports), lo_c, hi_c
(companies; nan for the token budget).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval  # noqa: E402
from scripts.analysis.report_robustness import company, load  # noqa: E402

TEN = [('ICER', 'Hybrid+dedup'), ('ICER', 'Calibrated Hybrid+CE+dedup'), ('ICER', 'IRCoT-style+dedup'),
       ('ICER', 'gte-FT+dedup'), ('ICER-FT', 'IRCoT-style+dedup'), ('ICER-FT', 'gte-FT+dedup')]
BUDGET = [('Hybrid+dedup', 'sel', 'tok_hybrid_dedup'), ('Calibrated Hybrid+CE+dedup', 'sel', 'tok_hybrid_ce_cal_dedup'),
          ('IRCoT-style+dedup', 'dedup', 'tokx_ircot_dedup'), ('gte-FT+dedup', 'dedup', 'tokx_gteft_dedup')]
SHORT = {'Hybrid+dedup': 'Hybrid+dedup', 'Calibrated Hybrid+CE+dedup': 'Calibrated', 'IRCoT-style+dedup': 'IRCoT+dedup',
         'gte-FT+dedup': 'gte-FT+dedup'}


def rows_of(d, m):
    x = d[d.method == m].drop_duplicates('rid').set_index('rid')
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--budget-sel', required=True)
    ap.add_argument('--budget-dedup', required=True)
    ap.add_argument('--dst', required=True)
    a = ap.parse_args()
    for corpus in ['test_gri', 'test_esrs']:
        out = []
        D = load(a.results, corpus)
        rid = sorted(set.intersection(*[set(d.index) for d in D.values()]))
        rep = D['ICER'].loc[rid, 'report'].to_numpy()
        comp = np.array([company(r) for r in rep])
        P = {n: 100 * d.loc[rid, 'pcov'].to_numpy() for n, d in D.items()}
        for t, b in TEN:
            d = P[t] - P[b]
            m, lo, hi = interval(d, rep)
            _, loc, hic = interval(d, comp)
            out.append(dict(group='ten', label=f'{t} $-$ {SHORT[b]}', est=m, lo_r=lo, hi_r=hi, lo_c=loc, hi_c=hic))
        sel = pd.read_csv(a.budget_sel.format(corpus=corpus), usecols=['rid', 'report', 'method', 'pcov'])
        ded = pd.read_csv(a.budget_dedup.format(corpus=corpus), usecols=['rid', 'report', 'method', 'pcov'])
        src = {'sel': sel, 'dedup': ded}
        ref = rows_of(sel, 'abl_tok_gain')
        B = {lab: rows_of(src[s], m) for lab, s, m in BUDGET}
        rb = sorted(set(ref.index).intersection(*[set(x.index) for x in B.values()]))
        repb = ref.loc[rb, 'report'].to_numpy()
        for lab, _, _ in BUDGET:
            d = 100 * (ref.loc[rb, 'pcov'].to_numpy() - B[lab].loc[rb, 'pcov'].to_numpy())
            m, lo, hi = interval(d, repb)
            out.append(dict(group='budget', label=f'ICER $-$ {SHORT[lab]}', est=m, lo_r=lo, hi_r=hi, lo_c=np.nan, hi_c=np.nan))
        F = pd.DataFrame(out)
        F.insert(0, 'y', np.arange(len(F)) + np.where(F.group == 'budget', 1, 0))  # gap between the two groups
        F.round(2).to_csv(os.path.join(a.dst, f'forest_{corpus.split("_")[1]}.csv'), index=False, na_rep='nan')
        print(f'== {corpus}: {len(rid)} requirements at ten chunks, {len(rb)} under the token budget')
        print(F.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
