"""Comparison under one token budget (B = 4,096 tokens) on the ESG-CID test splits.

Usage: python -I scripts/analysis/budget_table.py SELECT_RESULTS_DIR LLM_RESULTS_DIR [--sel-tag std_s0_main] [--llm-tag std_s0]
    [--extra-file PATTERN ...] [--exact]
Tokens are counted as characters / 4, or, with --exact, by the reader's tokenizer (run_select.py and
llm_baselines.py / raptor.py with --tok-file; the LLM rows are then tokx_*). With --exact the ICER rows are the
gain-ordered greedy (abl_tok_gain, the rule chosen on the tuning split; the reference of the differences) and the
cost-aware greedy by gain per token (abl_tok), and the deduplicated IRCoT-style and gte-FT rows come from
LLM_RESULTS_DIR/{corpus}_budget_dedup.csv (budget_dedup_rows.py).
SELECT_RESULTS_DIR holds test_{corpus}_{sel-tag}.csv from run_select.py (token-budget rankers, MMR, AdaGReS,
the Context Bubble-style selector and ICER under the budget, row abl_tok, R=0); LLM_RESULTS_DIR holds
test_{corpus}_{llm-tag}_llmbase_{setr,ircot}.csv and test_{corpus}_raptor.csv. --extra-file (repeatable) names another
run_select.py output ({corpus} is replaced by the corpus name) that supplies the rows missing from the first one,
such as the Context Bubble-style or BESC-style row of a later run. Prints PCov, Complete, PCov on the
dispersed subset (delta >= 2), mean chunks and tokens, and ICER minus each method with a cluster bootstrap over
reports (10,000 resamples, seed 0).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.bootstrap import interval  # noqa: E402

ROWS = [  # label, source, method
    ('Hybrid+CE', 'sel', 'tok_hybrid_ce'),
    ('Hybrid+dedup', 'sel', 'tok_hybrid_dedup'),
    ('Hybrid+CE+dedup', 'sel', 'tok_hybrid_ce_dedup'),
    ('Calibrated Hybrid+CE+dedup', 'sel', 'tok_hybrid_ce_cal_dedup'),
    ('MMR', 'sel', 'tok_mmr_0.9'),
    ('SetR-style', 'setr', 'tok_setr'),
    ('IRCoT-style', 'ircot', 'tok_ircot'),
    ('RAPTOR', 'raptor', 'tok_raptor'),
    ('AdaGReS', 'sel', 'tok_adagres'),
    ('Context Bubble-style', 'sel', 'tok_bubble'),
    ('BESC-style', 'sel', 'tok_besc'),
    ('ICER (R=0)', 'sel', 'abl_tok'),
]
EXACT_ICER = [('ICER (R=0), gain per token', 'sel', 'abl_tok'), ('ICER (R=0)', 'sel', 'abl_tok_gain')]
EXACT_DEDUP = {'Calibrated Hybrid+CE+dedup': ('gte-FT+dedup', 'dedup', 'tokx_gteft_dedup'),  # inserted after the row
               'IRCoT-style': ('IRCoT-style+dedup', 'dedup', 'tokx_ircot_dedup')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sel_dir')
    ap.add_argument('llm_dir')
    ap.add_argument('--sel-tag', default='std_s0_main')
    ap.add_argument('--llm-tag', default='std_s0')
    ap.add_argument('--extra-file', action='append', default=[])
    ap.add_argument('--exact', action='store_true', help='rows of the runs with the reader tokenizer counts')
    a = ap.parse_args()
    rows = ROWS
    if a.exact:
        rows = []
        for label, s, m in ROWS[:-1]:
            rows.append((label, s, m.replace('tok_', 'tokx_') if s != 'sel' else m))
            if label in EXACT_DEDUP:
                rows.append(EXACT_DEDUP[label])
        rows += EXACT_ICER
    for corpus in ['test_gri', 'test_esrs']:
        src = {'sel': os.path.join(a.sel_dir, f'{corpus}_{a.sel_tag}.csv'),
               'setr': os.path.join(a.llm_dir, f'{corpus}_{a.llm_tag}_llmbase_setr.csv'),
               'ircot': os.path.join(a.llm_dir, f'{corpus}_{a.llm_tag}_llmbase_ircot.csv'),
               'raptor': os.path.join(a.llm_dir, f'{corpus}_raptor.csv'),
               'dedup': os.path.join(a.llm_dir, f'{corpus}_budget_dedup.csv')}
        D = {}
        for label, s, m in rows:
            if not os.path.exists(src[s]):
                continue
            d = pd.read_csv(src[s])
            for x in a.extra_file if s == 'sel' else []:
                if (d.method == m).any():
                    break
                d = pd.read_csv(x.format(corpus=corpus))
            if 'tokens_exact' in d and a.exact:
                d['tokens'] = d['tokens_exact']
            elif 'tokens_c4' in d and 'tokens' not in d:
                d['tokens'] = d['tokens_c4']
            if 'tokens' not in d:
                d['tokens'] = np.nan
            d = d[d.method == m].drop_duplicates('rid').set_index('rid')
            if len(d):
                D[label] = d
        rid = sorted(set.intersection(*[set(d.index) for d in D.values()]))
        ref = D['ICER (R=0)'].loc[rid]
        rep = ref.report.to_numpy()
        print(f'== {corpus}: {len(rid)} requirements shared by all methods, {len(set(rep))} reports')
        print(f'{"method":28s} {"PCov":>6s} {"Cmpl":>6s} {"PCov2":>6s} {"chunks":>6s} {"tokens":>7s}   ICER - method [95%]')
        for label, _, _ in rows:
            if label not in D:
                print(f'{label:28s} (missing)')
                continue
            d = D[label]  # means over all requirements of the method; the difference over the shared ones
            tok = d.tokens.mean() if d.tokens.notna().all() and (d.tokens > 0).all() else float('nan')
            m, lo, hi = interval(100 * (ref.pcov.to_numpy() - d.loc[rid].pcov.to_numpy()), rep)
            print(f'{label:28s} {100 * d.pcov.mean():6.1f} {100 * d.complete.mean():6.1f} '
                  f'{100 * d.pcov[d.delta >= 2].mean():6.1f} {d.n_sel.mean():6.1f} {tok:7.0f}   '
                  f'{m:+.1f} [{lo:+.1f}, {hi:+.1f}]')


if __name__ == '__main__':
    main()
