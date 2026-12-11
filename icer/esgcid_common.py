"""Shared helpers for the ESG-CID analyses: loading, page text, content-index detection, dispersion."""
import re

import numpy as np
import pandas as pd

SPLITS = ['train', 'dev', 'test_gri', 'test_esrs']
# GRI ids (GRI 2-1, 305-1), ESRS ids (ESRS 2, E1-6, S1-11, G1-2) and ESRS 2 disclosure codes (BP-1, IRO-2, ...)
ID_RE = re.compile(r'\b(?:GRI\s?\d{1,3}(?:-\d{1,2})?|\d{3}-\d{1,2}|ESRS\s?[0-9ES]\d?|(?:BP|GOV|SBM|IRO|MDR)-\d|[ESG]\d-\d{1,2})\b')
INDEX_KW = re.compile(r'(?i)content\s+index|gri\s+index|esrs\s+index|\bindices\b|index\s+of\s+(?:disclosure|esrs|gri)'
                      r'|list\s+of\s+(?:material\s+)?(?:drs|disclosure requirements)|disclosure\s+requirements?\s+(?:covered|index)')
HEAD_RE = re.compile(r'(?i)\b(?:page|pages|location|reference|omission|disclosure\s+title|indicator\s+no|reason)\b')
PARAREF_RE = re.compile(r'\b(?:ESRS\s?)?[ESG]\d-\d{1,2}-\d{1,3}\b')
START_RE = re.compile(r'<START\s*\d+>')


def load(data_dir, cfg, split):
    return pd.read_parquet(f'{data_dir}/{cfg}/{split}-00000-of-00001.parquet')


def page_table(docs):
    """One row per (report, page) with concatenated chunk text and identifier statistics."""
    pg = (docs.groupby(['report_name', 'chunk_page_index'])['chunk_text']
          .apply(lambda x: ' '.join(x)).reset_index())
    pg['n_id'] = pg.chunk_text.apply(lambda t: len(ID_RE.findall(t)))
    pg['n_char'] = pg.chunk_text.str.len().clip(lower=1)
    pg['id_per_kchar'] = pg.n_id / (pg.n_char / 1000)
    pg['kw'] = pg.chunk_text.str.contains(INDEX_KW)
    pg['n_head'] = pg.chunk_text.apply(lambda t: len(HEAD_RE.findall(t)))
    pg['n_pararef'] = pg.chunk_text.apply(lambda t: len(PARAREF_RE.findall(t)))
    # index table: dense identifiers plus table-header words; paragraph-level references in body text excluded
    body_refs = pg.n_pararef >= pg.n_id / 2
    rule_a = (pg.n_id >= 10) & (pg.id_per_kchar >= 3) & ((pg.n_head >= 2) | pg.kw)
    rule_b = (pg.n_id >= 12) & (pg.id_per_kchar >= 8)
    pg['is_index'] = (rule_a | rule_b) & ~body_refs
    return pg


def runs(pages):
    """Maximal runs of consecutive page indices."""
    p = np.array(sorted(set(pages)))
    return [] if len(p) == 0 else [list(r) for r in np.split(p, np.where(np.diff(p) > 1)[0] + 1)]


def report_of(query_id):
    return re.search(r'/([^/|]+)\.pdf\|', query_id).group(1)


def load_queries(data_dir, split):
    """Queries deduplicated by query_id (a report can list one requirement twice with different titles)."""
    q = load(data_dir, 'queries', split)
    q['query_text'] = q.query_text.fillna('').str.strip()
    return (q.groupby('query_id', sort=False)
            .agg(standard_id=('standard_id', 'first'),
                 query_text=('query_text', lambda t: ' / '.join(dict.fromkeys(x for x in t if x))),
                 n_rows=('query_text', 'size'))
            .reset_index())
