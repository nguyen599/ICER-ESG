"""Report-level robustness of the main comparison: company-disjoint test reports, per-report PCov and
leave-one-report-out (LORO) differences.

Usage: python -I scripts/analysis/report_robustness.py RESULTS_DIR [--overlap R1,R2,...] [--out per_report.csv] [--by-company]
--overlap: test reports whose company also has a report in the training or tuning data (removed in the
company-disjoint rows). Intervals: paired cluster bootstrap over reports (10,000 resamples, seed 0), and the
small-cluster CR2 interval with t(G - 1) quantiles (bootstrap.cr2_interval); with --by-company, both over companies
(reports of one company resampled together) and leaving one company out.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import cr2_interval, interval, n_better  # noqa: E402

OVERLAP = 'HYUNDAI_2023,HYUNDAI_2024,TRELLEBORG_2023,TRAIN_90,HYUNDAI_2023_ESRS,HYUNDAI_2024_ESRS'
METHODS = {  # name: (file pattern, method)
    'ICER': ('{c}_std_s0_rr2.csv', 'icer_R2'),
    'ICER R=0': ('{c}_std_s0_rr2.csv', 'icer_R0'),
    'ICER-FT': ('{c}_ft_s0_ftrr2.csv', 'icer_R2'),
    'Hybrid+dedup': ('{c}_std_s0_main.csv', 'hybrid_dedup'),
    'Hybrid+CE+dedup': ('{c}_std_s0_main.csv', 'hybrid_ce_dedup'),
    'Calibrated Hybrid+CE+dedup': ('{c}_std_s0_main.csv', 'hybrid_ce_cal_dedup'),
    'gte-FT+dedup': ('{c}_rank_gte-ft.csv', 'gte-ft_dedup'),
    'IRCoT-style+dedup': ('{c}_std_s0_llmbase_ircot.csv', 'ircot_dedup'),
    'SetR-style': ('{c}_std_s0_llmbase_setr.csv', 'setr'),
}
ALIAS = {'TRAIN_90': 'SK INC'}  # TRAIN_90 is the 2023 report of SK Inc.


def company(report):
    """Company of a test report: the report name without its year and the _ESRS suffix."""
    return ALIAS.get(report, report.replace('_ESRS', '').rsplit('_', 1)[0])


PAIRS = [('ICER', b) for b in ['Hybrid+dedup', 'Calibrated Hybrid+CE+dedup', 'gte-FT+dedup', 'IRCoT-style+dedup', 'SetR-style']] + \
        [('ICER R=0', 'Hybrid+dedup'), ('ICER-FT', 'gte-FT+dedup'), ('ICER-FT', 'IRCoT-style+dedup')]


def load(res, corpus):
    out = {}
    for name, (pat, m) in METHODS.items():
        f = os.path.join(res, pat.format(c=corpus))
        if os.path.exists(f):
            d = pd.read_csv(f, usecols=lambda c: c in ('rid', 'report', 'method', 'pcov'))
            d = d[d.method == m].drop_duplicates('rid').set_index('rid')
            if len(d):
                out[name] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--overlap', default=OVERLAP)
    ap.add_argument('--out', default='')
    ap.add_argument('--by-company', action='store_true', help='cluster by company instead of report')
    a = ap.parse_args()
    overlap = set(a.overlap.split(','))
    per = []
    for corpus in ['test_gri', 'test_esrs']:
        D = load(a.results, corpus)
        rid = sorted(set.intersection(*[set(d.index) for d in D.values()]))
        rep_name = D['ICER'].loc[rid, 'report'].to_numpy()
        P = {n: 100 * d.loc[rid, 'pcov'].to_numpy() for n, d in D.items()}
        reports = sorted(set(rep_name))
        print(f'== {corpus}: {len(rid)} requirements, {len(reports)} reports, '
              f'{sum(r in overlap for r in reports)} with company overlap')
        # clusters of the bootstrap and of leave-one-out: reports, or companies with --by-company
        rep = np.array([company(r) for r in rep_name]) if a.by_company else rep_name
        overlap_c = {company(r) for r in overlap} if a.by_company else overlap
        if a.by_company:
            print(f'  {len(set(rep))} companies: ' + ', '.join(sorted(set(rep))))
        for subset, mask in [('all', np.ones(len(rid), bool)), ('disjoint', ~np.isin(rep, list(overlap_c))),
                             ('overlap', np.isin(rep, list(overlap_c)))]:
            nrep = len(set(rep[mask]))
            unit = 'companies' if a.by_company else 'reports'
            print(f'  [{subset}: {nrep} {unit}, {mask.sum()} requirements] ' +
                  ', '.join(f'{n} {P[n][mask].mean():.1f}' for n in P))
            for t, b in PAIRS:
                if t not in P or b not in P:
                    continue
                d = P[t][mask] - P[b][mask]
                m, lo, hi = interval(d, rep[mask])
                nb, ng = n_better(d, rep[mask])
                _, tlo, thi = cr2_interval(d, rep[mask])
                line = f'    {t} - {b}: {m:+.1f} [{lo:+.1f}, {hi:+.1f}], CR2-t [{tlo:+.1f}, {thi:+.1f}], ahead in {nb}/{ng}'
                if subset == 'all':  # leave one report (or company) out
                    units = sorted(set(rep))
                    loro = [(P[t][rep != r] - P[b][rep != r]).mean() for r in units]
                    line += f'; LORO {min(loro):+.1f} to {max(loro):+.1f} (min without {units[int(np.argmin(loro))]})'
                print(line)
        for r in reports:
            mk = rep_name == r
            per.append(dict(corpus=corpus, report=r, overlap=r in overlap, n_req=int(mk.sum()),
                            **{n: round(float(P[n][mk].mean()), 1) for n in P}))
    per = pd.DataFrame(per)
    print(per.to_string(index=False))
    if a.out:
        per.to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
