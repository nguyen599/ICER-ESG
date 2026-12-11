"""Answer scoring for MMLongBench-Doc and MMESGBench with each benchmark's own scorer (Sections 5.3, 6.3 and 6.4).

score(gt, pred, fmt, bench) is the score in [0, 1] that the benchmark's eval_score gives the reader's short answer:
- bench='mmlb': eval_score of MMLongBench-Doc, copied in mmlb_eval_score.py (Apache-2.0).
- bench='mmesg': eval_score of MMESGBench (github.com/Zhanglei1103/MMESGBench, src/eval/eval_score.py at commit
  095c5bb6e547705fc2a7440fb825f07a989a61f4), reimplemented here because that repository states no licence. It
  shares the cleaning, float and exact-match rules of MMLongBench-Doc, but scores a string answer 1 when the cleaned
  gold answer occurs in the cleaned prediction, and otherwise by exact match or by its own ANLS (the rapidfuzz ratio
  of the prediction against each character of the gold string, as the original iterates over it; 0 below 0.5); an
  unanswerable question ('None') by exact match after cleaning; and a list by the share of gold items matched one to
  one by a difflib ratio above 0.8.
Both benchmarks extract the answer from free text with an LLM before scoring; our reader returns the short answer
directly, so no extraction is needed. An answer on which eval_score raises scores 0, as in the MMESGBench runner.
tests/check_official_scorers.py compares both functions with the original files.
summarize() gives accuracy and generalized F1 as eval_acc_and_f1 (the same in both benchmarks), accuracy on
single-page and cross-page questions as show_results, and the F1 of abstention on unanswerable questions.
"""
import ast
import re
from difflib import SequenceMatcher

from .mmlb_eval_score import eval_score as mmlb_eval_score, get_clean_string, is_exact_match

NA = 'Not answerable'


def indel_ratio(a, b):
    """rapidfuzz.fuzz.ratio(a, b) / 100 = 2 LCS(a, b) / (|a| + |b|); 1 for two empty strings."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
        prev = cur
    return 2 * prev[-1] / (len(a) + len(b))


def mmesg_anls(gt, pred, threshold=0.5):
    best = 0.0
    for ch in gt:  # as in the original, which passes the gold string where it expects a list of gold answers
        best = max(best, indel_ratio(pred.lower(), ch.lower()))
    return best if best >= threshold else 0.0


def joined(s):
    """A Str or None answer written as a list literal is joined with spaces; otherwise it is left as it is."""
    if isinstance(s, str) and s.startswith('[') and s.endswith(']'):
        try:
            v = ast.literal_eval(s)
            return ' '.join(v) if isinstance(v, list) else s
        except Exception:  # noqa: BLE001 - any failure keeps the string, as in the original
            return s
    return s


def safe_literal(s):
    """literal_eval with MMESGBench's repair of a missing ']' and of quotes inside words (syntax errors only)."""
    try:
        return ast.literal_eval(s)
    except SyntaxError:
        t = s.strip()
        if t.startswith('[') and not t.endswith(']'):
            t += ']'
        t = re.sub(r"(?<=\w)'(?=\w)", r"\\'", t)
        try:
            return ast.literal_eval(t)
        except Exception:  # noqa: BLE001
            return None


def mmesg_eval_score(gt, pred, answer_type):
    if answer_type in ('Int', 'Float'):  # the same rules as MMLongBench-Doc
        return mmlb_eval_score(gt, pred, answer_type)
    if answer_type in ('Str', 'None'):
        g, p = get_clean_string(joined(gt)), get_clean_string(joined(pred))
        if answer_type == 'None':
            return float(g == p)
        if g in p:
            return 1.0
        return float(g == p) if is_exact_match(g) else float(mmesg_anls(g, p))
    if isinstance(gt, str) and gt.startswith('['):
        gt = ast.literal_eval(gt)
    if not isinstance(gt, list):
        gt = [gt]
    if isinstance(pred, str) and pred.startswith('['):
        pred = safe_literal(pred)
    if not isinstance(pred, list):
        pred = [pred]
    if not gt or not pred or len(gt) != len(pred):
        return 0.0
    left, hit = [get_clean_string(x) for x in pred], 0
    for x in [get_clean_string(v) for v in gt]:
        for y in left:
            if SequenceMatcher(None, x, y).ratio() > 0.8:
                hit += 1
                left.remove(y)
                break
    return hit / len(gt)


def score(gt, pred, fmt, bench='mmlb'):
    """Score in [0, 1] of a prediction against the gold answer of format fmt (Int/Float/Str/List/None)."""
    f = mmesg_eval_score if bench == 'mmesg' else mmlb_eval_score
    try:
        return float(f(gt, pred, fmt))
    except Exception:  # noqa: BLE001 - an answer that the scorer cannot parse scores 0
        return 0.0


def bench_of(corpus):
    return 'mmesg' if corpus.startswith('mmesg') else 'mmlb'


def summarize(rows):
    """rows: dicts with score, answer (gold), pred and n_ev (number of evidence pages). Returns metrics in %."""
    n = len(rows)
    ans = [r for r in rows if r['answer'] != NA]
    una = [r for r in rows if r['answer'] == NA]
    acc = sum(r['score'] for r in rows) / max(1, n)
    rec = sum(r['score'] for r in ans) / max(1, len(ans))
    npred = sum(1 for r in rows if r['pred'] != NA)
    prec = sum(r['score'] for r in ans) / npred if npred else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    single = [r for r in rows if r['n_ev'] == 1]
    cross = [r for r in ans if r['n_ev'] != 1]
    pna = [r['pred'] == NA for r in rows]
    tp = sum(1 for r, p in zip(rows, pna) if p and r['answer'] == NA)
    up = tp / max(1, sum(pna))
    ur = tp / max(1, len(una))
    uf1 = 2 * up * ur / (up + ur) if up + ur else 0.0
    return {k: 100 * v for k, v in dict(acc=acc, f1=f1, single=sum(r['score'] for r in single) / max(1, len(single)),
                                         cross=sum(r['score'] for r in cross) / max(1, len(cross)), unans_f1=uf1).items()} | dict(
        n=n, n_single=len(single), n_cross=len(cross), n_unans=len(una))
