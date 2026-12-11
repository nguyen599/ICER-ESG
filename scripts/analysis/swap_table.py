"""Selection rules under the same relevance (Section 6.6): rows of the rule-swap table and the page-independence
sensitivity, from run_select --llm-rel results (results/esgcid/*_std_s0g_swap.csv).

Usage: python -I scripts/analysis/swap_table.py TUNE.csv GRI.csv ESRS.csv
Every rule sees the same aspects, candidate pool and relevance: the calibrated cross-encoder relevance of ICER (CE)
or the relevance of ICER+LLM (the geometric mean with the LLM's gated judgment, Section 6.6). The free setting of a
rule (its threshold, per-aspect rank, candidate depth or trade-off) is chosen on TUNE by PCov; the test splits are
read only for the chosen settings. Prints per rule PCov, PCov_2 and Red, and bootstrap and CR2 intervals (clustered
by report) of ICER minus every other rule.
"""
import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import cr2_interval, interval  # noqa: E402

ICER = {'CE': 'icer0_l0.1_b0.5-0.25-0.25', 'LLM': 'abl_llm_geo_o0.5'}
# (row label, CE method or pattern, LLM method or pattern); a pattern is chosen on the tuning split
RULES = [
    ('Ranking + dedup', 'hybrid_ce_cal_dedup', 'llm_title_dedup_o0.5'),
    ('Top-k aspect-weighted relevance', 'topk_aspect_rel', 'swl_topk'),
    ('xQuAD', 'xquad_0.9', r'^swl_xquad_'),
    ('Per-chunk noisy-or coverage', 'abl_chunk', 'abl_swl_chunk'),
    ('Facility location (GeoRAG-style)', 'abl_fl', 'abl_swl_fl'),
    ('BESC-style greedy, binary cover', r'^sw_besc(r_r\d|_t[\d.]+)_p\d+$', r'^swl_besc_t[\d.]+_p\d+$'),
    ('DES-style count, binary cover', r'^sw_des(r_r\d|_t[\d.]+)$', r'^swl_des_t[\d.]+$'),
    ('DES-style count, binary cover + dedup', r'^sw_des(r_dedup_r\d|_dedup_t[\d.]+)$', r'^swl_des_dedup_t[\d.]+$'),
    ('ICER objective, binary relevance', r'^abl_sw_bin_t[\d.]+$', r'^abl_swl_bin_t[\d.]+$'),
    ('ICER objective, no structure prior', 'abl_noprior', 'abl_swl_noprior'),
    ('ICER', ICER['CE'], ICER['LLM']),
]
DEP = ['icer0_l0.1_b0.5-0.25-0.25', 'abl_dep_e0.25', 'abl_dep_e0.5', 'abl_dep_e0.75', 'abl_dep_e1.0']


def means(d):
    g = d.groupby('method')
    return pd.DataFrame({'pcov': g.pcov.mean(), 'pcov2': d[d.delta >= 2].groupby('method').pcov.mean(),
                         'red': g.red.mean(), 'n': g.size()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tune')
    ap.add_argument('gri')
    ap.add_argument('esrs')
    a = ap.parse_args()
    cols = ['rid', 'report', 'method', 'pcov', 'red', 'delta']
    tune = means(pd.read_csv(a.tune, usecols=cols))
    chosen = {}
    for label, *ms in RULES:
        for rel, m in zip(['CE', 'LLM'], ms):
            if m in tune.index:
                chosen[(label, rel)] = m
            else:
                c = tune[[bool(re.search(m, x)) for x in tune.index]]
                chosen[(label, rel)] = c.pcov.idxmax()
    print('chosen on tune:')
    for (label, rel), m in chosen.items():
        print(f'  {rel:3s} {label}: {m} (tune PCov {100 * tune.pcov[m]:.1f})')
    print('page independence on tune (eta 0 = ICER, 1 = max over pages):',
          {m: round(100 * tune.pcov[m], 1) for m in DEP})
    rows = {}
    for sp, f in [('GRI', a.gri), ('ESRS', a.esrs)]:
        d = pd.read_csv(f, usecols=cols)
        t = means(d)
        P = d.pivot_table(index='rid', columns='method', values='pcov') * 100
        rep = d.drop_duplicates('rid').set_index('rid').report.reindex(P.index)
        print(f'== {sp}: {len(P)} requirements; page independence:', {m: round(100 * t.pcov[m], 1) for m in DEP})
        for (label, rel), m in chosen.items():
            rows.setdefault(label, {})[(sp, rel, 'PCov')] = 100 * t.pcov[m]
            rows[label][(sp, rel, 'PCov2')] = 100 * t.pcov2[m]
            rows[label][(sp, rel, 'Red')] = 100 * t.red[m]
            if m == ICER[rel]:
                continue
            v = (P[ICER[rel]] - P[m]).dropna()
            mu, lo, hi = interval(v.to_numpy(), rep[v.index].to_numpy())
            _, tl, th = cr2_interval(v.to_numpy(), rep[v.index].to_numpy())
            print(f'  {rel} ICER - {label}: {mu:+.1f} boot [{lo:+.1f}, {hi:+.1f}] CR2 [{tl:+.1f}, {th:+.1f}]')
    T = pd.DataFrame(rows).T
    T.columns = pd.MultiIndex.from_tuples(T.columns)
    print(T.reindex([r[0] for r in RULES]).round(1).to_string())


if __name__ == '__main__':
    main()
