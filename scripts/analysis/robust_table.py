"""Robustness of ICER without re-retrieval (Sections S10 and S11, Tables S8 to S10): the rob_* rows of run_select.py --robust.

Usage: python -I scripts/analysis/robust_table.py RESULTS [--tag std_s0g_rob] [--ce-tag std_s0g_robce]
Reads RESULTS/test_{gri,esrs}_{tag}.csv or .csv.gz (results/esgcid of the release). Prints, per split, in points of the metric (mean over requirements) and with
paired 95% intervals from a bootstrap over reports (10,000 resamples):
  A. less reliable aspects and relevance: without the highest-weighted aspect, without a random 25 or 50% of the
     aspects (mean of three seeds), Gaussian noise on the logit of the aspect relevance (mean of two seeds), uniform
     weights without numeric match; the PCov of the smaller pools; differences to ICER and to Hybrid+dedup.
  B. pool and objective: ICER's objective and the calibrated title ranking with page deduplication, each on the
     title's hybrid list alone and on ICER's pool (title list and every aspect's list); with --ce-tag also for the
     calibration on the cross-encoder logit alone.
  C. budgets: PCov and SegCov at k = 5 to 30 for ICER, Hybrid+dedup and the calibrated ranking, overall and by
     evidence dispersion (delta = 1, 2-3, >= 4), and k proportional to the number of aspects (kasp).
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval  # noqa: E402

SPLITS = ['test_gri', 'test_esrs']
ICER = 'icer0_l0.1_b0.5-0.25-0.25'
HYB, CAL = 'hybrid_dedup', 'hybrid_ce_cal_dedup'
SEEDED = {'rob_drop0.25': 3, 'rob_drop0.5': 3, 'rob_noise0.5': 2, 'rob_noise1.0': 2, 'rob_noise2.0': 2}


def load(path):
    if not os.path.exists(path) and os.path.exists(path + '.gz'):
        path += '.gz'
    d = pd.read_csv(path, usecols=['rid', 'report', 'delta', 'n_gold', 'method', 'pcov', 'segcov', 'complete', 'k_q'])
    for base, n in SEEDED.items():  # average the seeds of a variant per requirement
        for suf in ('', '_pool'):
            ms = [f'{base}_s{s}{suf}' for s in range(n)]
            x = d[d.method.isin(ms)]
            if len(x):
                g = x.groupby(['rid', 'report', 'delta', 'n_gold'], as_index=False)[['pcov', 'segcov', 'complete']].mean()
                d = pd.concat([d, g.assign(method=base + suf)], ignore_index=True)
    return d


def wide(d, metric):
    return d.pivot_table(index=['rid', 'report', 'delta'], columns='method', values=metric, aggfunc='first')


def fmt(m, lo, hi):
    return f'{100 * m:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})'


def diff(W, a, b, mask=None):
    x = W[[a, b]].dropna()
    if mask is not None:
        x = x[mask.reindex(x.index).fillna(False).to_numpy()]
    return interval((x[a] - x[b]).to_numpy(), x.index.get_level_values('report'))


def part_a(D):
    print('\nA. Less reliable aspects and relevance (PCov@10; differences to ICER and to Hybrid+dedup)')
    rows = [(ICER, 'ICER R=0'), ('rob_drop_top', 'without top-weighted aspect'), ('rob_drop0.25', 'without 25% of aspects'),
            ('rob_drop0.5', 'without 50% of aspects'), ('rob_noise0.5', 'noise sd 0.5'), ('rob_noise1.0', 'noise sd 1'),
            ('rob_noise2.0', 'noise sd 2'), ('rob_simple', 'uniform weights, no numeric'), (CAL, 'Calibrated Hybrid+CE+dedup'),
            (HYB, 'Hybrid+dedup')]
    for c in SPLITS:
        W = wide(D[c], 'pcov')
        print(f'  {c}  (pool PCov: full {100 * W["pool"].mean():.1f})')
        for m, name in rows:
            if m not in W:
                continue
            pool = f'  pool {100 * W[m + "_pool"].mean():.1f}' if m + '_pool' in W else ''
            dI = fmt(*diff(W, m, ICER)) if m != ICER else ''
            dH = fmt(*diff(W, m, HYB)) if m != HYB else ''
            print(f'    {name:30s} {100 * W[m].mean():5.1f}  vs ICER {dI:24s} vs Hybrid+dedup {dH:24s}{pool}')


def part_b(D, label):
    print(f'\nB. Pool x objective ({label}; PCov@10)')
    cells = [('rob_titlepool', 'ICER objective, title list'), (ICER, 'ICER objective, ICER pool'),
             ('rob_titlepool_cal_dedup', 'calibrated ranking, title list'), ('rob_fullpool_cal_dedup', 'calibrated ranking, ICER pool'),
             (CAL, 'Calibrated Hybrid+CE+dedup'), (HYB, 'Hybrid+dedup')]
    for c in SPLITS:
        W = wide(D[c], 'pcov')
        print(f'  {c}  pool PCov: title list {100 * W["rob_titlepool_pool"].mean():.1f}, ICER pool {100 * W["pool"].mean():.1f}')
        for m, name in cells:
            print(f'    {name:32s} {100 * W[m].mean():5.1f}')
        for a_, b_, what in [(ICER, 'rob_titlepool', 'per-aspect lists under ICER'),
                             ('rob_fullpool_cal_dedup', 'rob_titlepool_cal_dedup', 'per-aspect lists under calibrated ranking'),
                             ('rob_titlepool', 'rob_titlepool_cal_dedup', 'objective on the title list'),
                             (ICER, 'rob_fullpool_cal_dedup', 'objective on ICER pool'),
                             (ICER, CAL, 'ICER - Calibrated Hybrid+CE+dedup')]:
            print(f'    {what:45s} {fmt(*diff(W, a_, b_))}')


def part_c(D):
    print('\nC. Budgets (PCov and SegCov; ICER - Hybrid+dedup and ICER - calibrated ranking)')
    ks = [(5, 'rob_k5'), (10, None), (15, 'rob_k15'), (20, 'rob_k20'), (30, 'rob_k30')]
    strata = [('all', lambda x: x >= 0), ('delta=1', lambda x: x == 1), ('delta=2-3', lambda x: (x >= 2) & (x <= 3)),
              ('delta>=4', lambda x: x >= 4)]
    for c in SPLITS:
        for metric in ('pcov', 'segcov'):
            W = wide(D[c], metric)
            dl = pd.Series(W.index.get_level_values('delta'), index=W.index)
            print(f'  {c} {metric}')
            for sname, f in strata:
                mask = f(dl)
                parts = []
                for k, p in ks:
                    mi, mh, mc = (ICER, HYB, CAL) if p is None else (f'{p}_icer', f'{p}_hybrid_dedup', f'{p}_cal_dedup')
                    x = W[mask]
                    dh = diff(W, mi, mh, mask)
                    dc = diff(W, mi, mc, mask)
                    parts.append(f'k={k}: {100 * x[mi].mean():.1f}/{100 * x[mh].mean():.1f}/{100 * x[mc].mean():.1f} '
                                 f'dH {fmt(*dh)} dC {fmt(*dc)}')
                print(f'    {sname} (n={int(mask.sum())})')
                for s in parts:
                    print('      ' + s)
            kq = D[c][D[c].method == 'rob_kasp_icer'].set_index('rid').k_q
            print(f'    kasp: mean k {kq.mean():.2f} (median {kq.median():.0f}, {kq.min():.0f} to {kq.max():.0f})')
            for sname, f in strata:
                mask = f(dl)
                print(f'      {sname}: ICER kasp {100 * W[mask]["rob_kasp_icer"].mean():.1f} vs k=10 {100 * W[mask][ICER].mean():.1f}  '
                      f'{fmt(*diff(W, "rob_kasp_icer", ICER, mask))};  kasp ICER - Hybrid+dedup kasp '
                      f'{fmt(*diff(W, "rob_kasp_icer", "rob_kasp_hybrid_dedup", mask))}; mean k '
                      f'{kq.reindex(W[mask].index.get_level_values("rid")).mean():.1f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--tag', default='std_s0g_rob')
    ap.add_argument('--ce-tag', default='')
    a = ap.parse_args()
    D = {c: load(f'{a.results}/{c}_{a.tag}.csv') for c in SPLITS}
    part_a(D)
    part_b(D, 'calibration of the paper: CE logit and hybrid rank')
    if a.ce_tag:
        part_b({c: load(f'{a.results}/{c}_{a.ce_tag}.csv') for c in SPLITS}, 'calibration on the CE logit alone')
    part_c(D)


if __name__ == '__main__':
    main()
