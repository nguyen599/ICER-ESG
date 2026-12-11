"""Section map and cross-references from flattened ESG-CID text (Section 4.2, text tier).

1. Table of contents: among the first ten pages, find title--page-number pairs (either order);
   a page is a TOC page if it has >= 5 pairs whose numbers mostly increase.
2. Offset between printed and PDF page numbers: the offset at which most TOC titles reappear.
3. Each page gets the title of the last section that starts on or before it.
4. Reports without a usable TOC: running headers, i.e. strings repeated at the start of three or
   more consecutive pages.
5. Cross-references: 'see page 35', 'see p. 12', 'on page 35' ... mapped with the same offset.
Usage: python -I scripts/data/section_map.py OUT [--corpora tune,test_gri,test_esrs]
Writes OUT/sections/{corpus}_pages.parquet (report, page, section, source) and
OUT/sections/{corpus}_xref.parquet (uid, target_page) and prints coverage statistics.
"""
import argparse
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

WS = re.compile(r'\s+')
END = re.compile(r'<\d+ END>')
# number then title ("5   Chair letter") or title then number ("Chair letter .... 5")
NUM_FIRST = re.compile(r'(?:^|\s{2,})(\d{1,3})\s{1,6}([A-Z][A-Za-z&,’\'():/\- ]{2,70}?)(?=\s{2,}\d{1,3}\s|\s*$|\s{3,})')
TITLE_FIRST = re.compile(r'([A-Z][A-Za-z&,’\'():/\- ]{2,70}?)\s*(?:\.{2,}|…+|\s{2,}|\s-\s)\s*(\d{1,3})(?=\s{2,}|\s*$)')
XREF = re.compile(r'(?i)\b(?:see|refer to|on|in)\s+(?:also\s+)?(?:page|p\.|pp\.)\s*(\d{1,3})\b')


def norm(s):
    return WS.sub(' ', s).strip().lower()


def toc_pairs(text, npages):
    best = []
    for rx, order in [(NUM_FIRST, 'nt'), (TITLE_FIRST, 'tn')]:
        pairs = []
        for m in rx.finditer(text):
            n, t = (m.group(1), m.group(2)) if order == 'nt' else (m.group(2), m.group(1))
            n = int(n)
            t = WS.sub(' ', t).strip(' -:')
            if 1 <= n <= npages + 30 and 3 <= len(t) <= 70 and len(t.split()) <= 10:
                pairs.append((n, t))
        if len(pairs) >= 5:
            inc = np.mean([b[0] >= a[0] for a, b in zip(pairs, pairs[1:])])
            if inc >= 0.6 and len(pairs) > len(best):
                best = pairs
    return best


def page_texts(g):
    """Text of each page: chunks are 2,048 characters with overlap; keep the first chunk's start and
    concatenate the rest (overlap does not matter for matching)."""
    return {p: END.sub(' ', ' '.join(x.text)) for p, x in g.groupby('page')}


def build_report(g):
    pt = page_texts(g)
    npages = max(pt) + 1
    pairs = []
    for p in range(min(10, npages)):
        pairs += toc_pairs(pt.get(p, ''), npages)
    pairs = list(dict.fromkeys(pairs))
    src = 'none'
    sec = {}
    off = 0
    if len(pairs) >= 5:
        low = {p: norm(t) for p, t in pt.items()}
        score = Counter()
        for n, t in pairs:
            tn = norm(t)
            if len(tn) < 6:
                continue
            for o in range(-12, 13):
                q = n - 1 + o
                if q in low and q >= 2 and tn in low[q][:600]:
                    score[o] += 1
        if score:
            off, hits = score.most_common(1)[0]
            if hits >= 2:
                # keep entries whose title reappears on the mapped page or the next one
                starts = sorted({(n - 1 + off, t) for n, t in pairs if 0 <= n - 1 + off < npages
                                 and any(norm(t) in low.get(n - 1 + off + d, '') for d in (0, 1))})
                cur = None
                j = 0
                for p in range(npages):
                    while j < len(starts) and starts[j][0] <= p:
                        cur = starts[j][1]
                        j += 1
                    if cur:
                        sec[p] = cur
                src = 'toc'
    if src == 'none':  # running headers
        heads = {}
        for p, t in pt.items():
            w = WS.sub(' ', t).strip().split(' ')
            heads[p] = w[:8]
        for p in range(npages):
            for L in range(6, 1, -1):
                h = heads.get(p, [])[:L]
                if len(h) < L or not any(x[:1].isalpha() for x in h):
                    continue
                run = [q for q in range(p - 2, p + 3) if heads.get(q, [])[:L] == h]
                # three or more consecutive pages around p share this prefix
                runs, k = 0, None
                for q in sorted(run):
                    runs = runs + 1 if k is not None and q == k + 1 else 1
                    k = q
                    if runs >= 3:
                        break
                if runs >= 3:
                    sec[p] = ' '.join(h)
                    break
        if len(sec) >= 0.2 * npages:
            src = 'header'
        else:
            sec = {}
    return src, sec, off, npages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpora', default='tune,test_gri,test_esrs')
    a = ap.parse_args()
    os.makedirs(f'{a.out}/sections', exist_ok=True)
    for cn in a.corpora.split(','):
        c = pd.read_parquet(f'{a.out}/corpus/{cn}.parquet')
        rows, xr, stat = [], [], []
        for rep, g in c.groupby('report'):
            src, sec, off, npages = build_report(g)
            stat.append((rep, src, off, len(sec) / npages, len(set(sec.values()))))
            for p in range(npages):
                rows.append((rep, p, sec.get(p, ''), src))
            for u, t, ix in zip(g.uid, g.text, g.is_index):
                if ix:
                    continue
                for m in XREF.finditer(t):
                    tgt = int(m.group(1)) - 1 + off
                    if 0 <= tgt < npages:
                        xr.append((u, tgt))
        pd.DataFrame(rows, columns=['report', 'page', 'section', 'source']).to_parquet(f'{a.out}/sections/{cn}_pages.parquet')
        xdf = pd.DataFrame(xr, columns=['uid', 'target_page']).drop_duplicates()
        xdf.to_parquet(f'{a.out}/sections/{cn}_xref.parquet')
        st = pd.DataFrame(stat, columns=['report', 'source', 'offset', 'page_share', 'n_sections'])
        nonidx = (~c.is_index).sum()
        print(f'== {cn}: {len(st)} reports, toc {sum(st.source == "toc")}, header {sum(st.source == "header")}, '
              f'none {sum(st.source == "none")}; chunks with a cross-reference {xdf.uid.nunique() / nonidx:.1%}')
        print(st.to_string(index=False))


if __name__ == '__main__':
    main()
