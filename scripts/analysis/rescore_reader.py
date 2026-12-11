"""Rescore reader result files with the benchmark's official scorer (qa_eval.score) and report what changes.

Usage: python -I scripts/analysis/rescore_reader.py DST_DIR FILE.csv [FILE.csv ...]
The benchmark is taken from the file name (mmesg_* or mmlb_*). Writes DST_DIR/<file name> with the new score and
the old one as score_old, and prints per file and method the number of answers whose score changes and the accuracy
before and after.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.qa_eval import bench_of, score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dst')
    ap.add_argument('files', nargs='+')
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    for p in a.files:
        name = os.path.basename(p)
        b = bench_of(name)
        d = pd.read_csv(p, keep_default_na=False, dtype={'pred': str, 'answer': str, 'fmt': str})
        d['score_old'] = d.score.astype(float)
        d['score'] = [score(r.answer, r.pred, r.fmt, bench=b) for r in d.itertuples()]
        d.to_csv(os.path.join(a.dst, name), index=False)
        for m, g in d.groupby('method', sort=False):
            ch = (g.score - g.score_old).abs() > 1e-9
            print(f'{name} [{b}] {m}: {int(ch.sum())} of {len(g)} answers change score; accuracy '
                  f'{100 * g.score_old.mean():.1f} -> {100 * g.score.mean():.1f}')


if __name__ == '__main__':
    main()
