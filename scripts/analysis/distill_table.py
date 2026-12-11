"""ICER-D (Section 6.7): ICER and the calibrated ranking under the released, the page-label fine-tuned and the
distilled cross-encoder, against ICER+LLM, from run_select results on the same pools (only the cross-encoder scores
differ between the variants).

Usage: python -I scripts/analysis/distill_table.py --base GRI.csv ESRS.csv --run NAME GRI.csv ESRS.csv [--run NAME GRI.csv ESRS.csv ...]
       [--ref NAME]
--base: the run of the released cross-encoder with --llm-rel (results/esgcid/test_*_std_s0g_swap.csv), which also
holds ICER+LLM; --run: a rescored variant (run_select --variant std_s0d ...). Prints PCov and PCov_2 per split and
the bootstrap and CR2 intervals (clustered by report) of ICER in each run minus ICER with the released model, minus
the calibrated ranking of the same run and minus ICER+LLM; --ref names the run (default: the first) whose ICER is also
compared with every other run.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import cr2_interval, interval  # noqa: E402

ICER, RANK, LLM = 'icer0_l0.1_b0.5-0.25-0.25', 'hybrid_ce_cal_dedup', 'abl_llm_geo_o0.5'


def load(f):
    d = pd.read_csv(f, usecols=['rid', 'report', 'method', 'pcov', 'delta'])
    P = d.pivot_table(index='rid', columns='method', values='pcov') * 100
    meta = d.drop_duplicates('rid').set_index('rid').reindex(P.index)
    return P, meta


def ci(a, b, rep):
    v = (a - b).dropna()
    g = rep[v.index].to_numpy()
    mu, lo, hi = interval(v.to_numpy(), g)
    _, clo, chi = cr2_interval(v.to_numpy(), g)
    return f'{mu:+.1f} [{lo:+.1f}, {hi:+.1f}] CR2 [{clo:+.1f}, {chi:+.1f}] (n={len(v)})'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', nargs=2, required=True)
    ap.add_argument('--run', nargs=3, action='append', required=True, metavar=('NAME', 'GRI', 'ESRS'))
    ap.add_argument('--ref', default='')
    a = ap.parse_args()
    ref = a.ref or a.run[0][0]
    for i, sp in enumerate(['GRI', 'ESRS']):
        B, meta = load(a.base[i])
        rep, dis = meta.report, meta.delta >= 2
        runs = {name: load(fs[i])[0].reindex(B.index) for name, *fs in a.run}
        print(f'== {sp}: {len(B)} requirements ({int(dis.sum())} dispersed)')

        def row(label, s):
            print(f'  {label:34s} PCov {s.mean():5.1f}  PCov_2 {s[dis].mean():5.1f}')
        row('ranking + dedup, released CE', B[RANK])
        row('ICER, released CE', B[ICER])
        for name, R in runs.items():
            row(f'ranking + dedup, {name}', R[RANK])
            row(f'ICER, {name}', R[ICER])
        row('ICER+LLM', B[LLM])
        for name, R in runs.items():
            print(f'  ICER {name} - ICER released:  {ci(R[ICER], B[ICER], rep)}')
            print(f'  ICER {name} - ranking {name}: {ci(R[ICER], R[RANK], rep)}')
            print(f'  ICER {name} - ICER+LLM:       {ci(R[ICER], B[LLM], rep)}')
            if name != ref:
                print(f'  ICER {ref} - ICER {name}:     {ci(runs[ref][ICER], R[ICER], rep)}')


if __name__ == '__main__':
    main()
