"""Check that icer.qa_eval.score gives the scores of the official MMLongBench-Doc and MMESGBench scorers.

Downloads eval/eval_score.py of MMLongBench-Doc and src/eval/eval_score.py of MMESGBench at the commits named in
icer/qa_eval.py (or reads them from --mmlb / --mmesg), and compares both scorers with ours on synthetic answers and,
with --reader, on every row of reader result files (rid, pred, answer, fmt; the benchmark is taken from the file
name, mmesg_* or mmlb_*). In the originals, eval() of answer strings is replaced by ast.literal_eval(), so that no
prediction is executed, and an exception scores 0. The MMESGBench original needs rapidfuzz (pip install rapidfuzz).

Usage: python -I tests/check_official_scorers.py [--reader results/mmesg_reader_icer.csv ...]
"""
import argparse
import ast
import importlib.util
import os
import sys
import tempfile
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # repository root
from icer.qa_eval import score  # noqa: E402

URLS = {'mmlb': 'https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/'
                '263f15dbd33f483e7c84e2d51ed4ae9213f6f4b3/eval/eval_score.py',
        'mmesg': 'https://raw.githubusercontent.com/Zhanglei1103/MMESGBench/'
                 '095c5bb6e547705fc2a7440fb825f07a989a61f4/src/eval/eval_score.py'}
CASES = [  # (gold, prediction, format)
    ('5551234567', '5551234568', 'Str'), ('2026-11', '2026-12', 'Str'), ('10:30', '10:31', 'Str'),
    ('Not answerable', 'Not answerable', 'None'), ('Not answerable', 'not answerable.', 'None'),
    ('12', '12.0', 'Int'), ('1,200', '1200', 'Int'), ('0.25', '25%', 'Float'), ('3.14', '3.1416', 'Float'),
    ('12.5%', '12.5', 'Float'), ('carbon dioxide', 'Carbon dioxide (CO2)', 'Str'), ('Scope 3', 'scope 3 emissions', 'Str'),
    ("['a', 'b']", '["b", "a"]', 'List'), ("['solar', 'wind']", 'solar, wind', 'List'), ("[1, 2]", '[1, 2]', 'List'),
    ("['Board of Directors', 'CEO']", "['board of directors', 'Chief Executive']", 'List'), ('x', 'Not answerable', 'Str'),
    ("['a', 'b'", "['a', 'b'", 'List'), ('page 4', 'Page 4', 'Str'), ('https://a.org', 'https://a.org/', 'Str'),
    ('2,000 tonnes', '2000 tonnes', 'Str'), ('abc', '', 'Str'), ('', 'abc', 'Str'), ("['x y']", "['x y']", 'Str'),
]


def load_original(name, path):
    if not path:
        path = os.path.join(tempfile.mkdtemp(), f'{name}_eval_score.py')
        urllib.request.urlretrieve(URLS[name], path)
    spec = importlib.util.spec_from_file_location(f'orig_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    mod.eval = ast.literal_eval  # module globals shadow the builtins inside the original functions
    mod.print = lambda *a, **k: None
    spec.loader.exec_module(mod)
    mod.eval, mod.print = ast.literal_eval, (lambda *a, **k: None)

    def f(gt, pred, fmt):
        try:
            return float(mod.eval_score(gt, pred, fmt))
        except Exception:  # noqa: BLE001
            return 0.0
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mmlb', default='')
    ap.add_argument('--mmesg', default='')
    ap.add_argument('--reader', nargs='*', default=[])
    a = ap.parse_args()
    orig = {b: load_original(b, getattr(a, b)) for b in ('mmlb', 'mmesg')}
    bad = 0
    for b, f in orig.items():
        for gt, pred, fmt in CASES:
            o, m = f(gt, pred, fmt), score(gt, pred, fmt, bench=b)
            if abs(o - m) > 1e-9:
                bad += 1
                print(f'{b}: {gt!r} / {pred!r} ({fmt}): official {o:.4f}, ours {m:.4f}')
    print(f'{len(CASES)} synthetic cases per benchmark, {bad} differences')
    if a.reader:
        import pandas as pd
        for p in a.reader:
            b = 'mmesg' if os.path.basename(p).startswith('mmesg') else 'mmlb'
            d = pd.read_csv(p, keep_default_na=False, dtype=str)
            diff = sum(abs(orig[b](r.answer, r.pred, r.fmt) - score(r.answer, r.pred, r.fmt, bench=b)) > 1e-9
                       for r in d.itertuples())
            bad += diff
            print(f'{p}: {len(d)} rows, {diff} differences from the official {b} scorer')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
