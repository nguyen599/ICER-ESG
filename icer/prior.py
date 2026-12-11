"""Per-report context and the structure prior pi(c) of Eq. (prior)."""
import re

import numpy as np
import pandas as pd

NUM_TOK = re.compile(r'^[\d.,%€$£()+\-–]*\d[\d.,%€$£()+\-–]*$')


def numeric_share(text):
    w = text.split()
    return sum(bool(NUM_TOK.match(x)) for x in w) / max(1, len(w))


class ReportCtx:
    """All non-index chunks of one report, with pages, sections, cross-references and the PageRank graph."""

    def __init__(self, g, sec_pages, xref, sec_emb):
        self.uids = g.uid.tolist()
        self.idx = {u: i for i, u in enumerate(self.uids)}
        self.pages = g.page.to_numpy()
        self.text = g.text.tolist()
        smap = dict(zip(sec_pages.page, sec_pages.section)) if sec_pages is not None else {}
        self.section = [smap.get(p, '') for p in self.pages]
        self.titles = [t for t in dict.fromkeys(self.section) if t]
        self.num = np.array([numeric_share(t) for t in self.text])
        n = len(self.uids)
        P = self.pages
        A = (np.abs(P[:, None] - P[None, :]) <= 1).astype(np.float64)
        sec = np.array(self.section, dtype=object)
        same = (sec[:, None] == sec[None, :]) & (sec[:, None] != '')
        A = np.maximum(A, 0.5 * same)
        for u, tgt in xref:
            if u in self.idx:
                A[self.idx[u], P == tgt] = 1.0
                A[P == tgt, self.idx[u]] = np.maximum(A[P == tgt, self.idx[u]], 1.0)
        np.fill_diagonal(A, 0)
        deg = A.sum(1, keepdims=True)
        self.T = np.divide(A, deg, out=np.zeros_like(A), where=deg > 0).T.copy()  # column-stochastic transpose
        # section-title embedding of every chunk (zeros when the report has no section map)
        dim = next(iter(sec_emb.values())).shape[0] if sec_emb else 1024
        self.sec_vec = np.stack([sec_emb.get(s, np.zeros(dim, dtype=np.float32)) if s else np.zeros(dim, dtype=np.float32)
                                 for s in self.section]) if n else np.zeros((0, dim))
        self.n = n

    def ppr(self, seed, alpha=0.15, n_iter=30):
        s = seed / seed.sum() if seed.sum() > 0 else np.full(self.n, 1 / self.n)
        v = s.copy()
        for _ in range(n_iter):
            v = alpha * s + (1 - alpha) * (self.T @ v)
        return v / v.max() if v.max() > 0 else v

    def prior_components(self, pool, R, w, asp, asp_vecs):
        """Components over all chunks of the report: aff (sum_a w_a max(0, cos(section, aspect))), ppr
        seeded with sum_a w_a r(a,c) on the initial pool, and the numeric share for quantitative aspects."""
        seed = np.zeros(self.n)
        wr = w @ R
        for j, u in enumerate(pool):
            seed[self.idx[u]] = wr[j]
        aff = np.clip(self.sec_vec @ asp_vecs.T, 0, None) @ w  # (n,)
        quant = sum(wi for x, wi in zip(asp, w) if x.get('type') == 'quantitative')
        nu = self.num / self.num.max() if self.num.max() > 0 else self.num
        return dict(aff=aff, ppr=self.ppr(seed), num=quant * nu)


def load_contexts(out, corpus_name, corpus, sec_emb, tier='text'):
    sp = pd.read_parquet(f'{out}/sections/{corpus_name}_pages{"_pdf" if tier == "pdf" else ""}.parquet')
    xr = pd.read_parquet(f'{out}/sections/{corpus_name}_xref.parquet')
    xr_by = {}
    rep_of = dict(zip(corpus.uid, corpus.report))
    for u, t in zip(xr.uid, xr.target_page):
        xr_by.setdefault(rep_of[u], []).append((u, t))
    ctx = {}
    for rep, g in corpus[~corpus.is_index].groupby('report'):
        ctx[rep] = ReportCtx(g, sp[sp.report == rep], xr_by.get(rep, []), sec_emb)
    return ctx


def simplex(step=0.25):
    k = int(round(1 / step))
    return [(i * step, j * step, round(1 - (i + j) * step, 4)) for i in range(k + 1) for j in range(k + 1 - i)]
