"""Rows of the LLM-relevance table (Table S14, Section S17) from run_select --llm-rel results on the test splits.

Usage: python -I scripts/analysis/llm_table.py GRI.csv ESRS.csv [--exclude-report REPORT ...]
GRI.csv, ESRS.csv: run_select.py --llm-rel results of the two test splits (results/esgcid/test_*_std_s0g_llm.csv).
Prints per method PCov, PCov_2, Red and the LLM-judged aspect coverage (AspCov), and bootstrap and CR2 intervals of
the main differences, clustered by report. --exclude-report drops reports first (Section S17: HELVAR_2023).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import cr2_interval, interval  # noqa: E402

ROWS = [('hybrid_dedup', 'Hybrid+dedup'), ('hybrid_ce_cal_dedup', 'Calibrated Hybrid+CE+dedup'),
        ('icer0_l0.1_b0.5-0.25-0.25', 'ICER R=0 (CE)'), ('llm_title_dedup_o0.5', 'LLM ranking + dedup'),
        ('abl_llm_single_o0.5', 'One LLM relevance, page-grouped'), ('des_llm_dedup', 'DES-style + dedup'),
        ('des_llm', 'DES-style'), ('abl_llm_o0.5', 'ICER, LLM aspects only'), ('abl_llm_geo_o0.5', 'ICER, CE x LLM'),
        ('abl_aspllm', 'ICER, aspect calibration on LLM labels')]
DIFFS = [('abl_llm_geo_o0.5', 'icer0_l0.1_b0.5-0.25-0.25'), ('abl_llm_geo_o0.5', 'des_llm_dedup'),
         ('abl_llm_geo_o0.5', 'abl_llm_single_o0.5'), ('abl_llm_geo_o0.5', 'llm_title_dedup_o0.5'),
         ('des_llm_dedup', 'llm_title_dedup_o0.5'), ('icer0_l0.1_b0.5-0.25-0.25', 'des_llm_dedup'),
         ('abl_aspllm', 'icer0_l0.1_b0.5-0.25-0.25')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gri')
    ap.add_argument('esrs')
    ap.add_argument('--exclude-report', nargs='*', default=[])
    a = ap.parse_args()
    out = {}
    for sp, f in [('gri', a.gri), ('esrs', a.esrs)]:
        d = pd.read_csv(f)
        d = d[d.method.isin([m for m, _ in ROWS]) & ~d.report.isin(a.exclude_report)]
        g = d.groupby('method')
        t = pd.DataFrame({'pcov': g.pcov.mean(), 'red': g.red.mean(), 'aspcov': g.aspcov.mean() if 'aspcov' in d else np.nan,
                          'pcov2': d[d.delta >= 2].groupby('method').pcov.mean()}) * 100
        out[sp] = t
        P = d.pivot_table(index='rid', columns='method', values='pcov') * 100
        A = d.pivot_table(index='rid', columns='method', values='aspcov') * 100 if 'aspcov' in d else None
        rep = d.drop_duplicates('rid').set_index('rid').report.reindex(P.index)
        print(f'== {sp}: {len(P)} requirements')
        for x, y in DIFFS:
            if x not in P or y not in P:
                continue
            for nm, M in [('PCov', P), ('AspCov', A)]:
                if M is None:
                    continue
                v = (M[x] - M[y]).dropna()
                mu, lo, hi = interval(v.to_numpy(), rep[v.index].to_numpy())
                _, tl, th = cr2_interval(v.to_numpy(), rep[v.index].to_numpy())
                print(f'  {nm} {x} - {y}: {mu:+.1f} boot [{lo:+.1f}, {hi:+.1f}] CR2 [{tl:+.1f}, {th:+.1f}]')
    T = pd.concat(out, axis=1)
    T.index = [dict(ROWS)[m] for m in T.index]
    print(T.reindex([n for _, n in ROWS]).round(1).to_string())


if __name__ == '__main__':
    main()
