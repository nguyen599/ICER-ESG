"""Evaluate rankers, redundancy control, xQuAD, GeoRAG-style, Decomposition+RRF and ICER selection
(without re-retrieval) on cached pools. No LLM calls.

Usage: python -I scripts/selection/run_select.py OUT --corpus tune --variant std_s0 --aspects aspects_qwen35_std_s0.json
       [--unit-mode std|title] [--fit-platt | --platt platt.json] [--grid] [--lam L --beta b1,b2,b3]
       [--drop-added]  (pools scored with score_pools.py --add-gold: remove the appended gold chunks)
       [--robust]  (robustness rows rob_*: fewer aspects, noisy relevance, the title list as pool, other budgets)
Writes OUT/results/{corpus}_{variant}_{tag}.csv (one row per requirement and method).
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))  # repository root
from icer.core import (Coverage, MixCoverage, adagres, besc, certificate, context_bubble, dedup_rank, fill_budget, greedy, mmr,  # noqa: E402
                       set_metrics, topk, xquad)
from icer.prior import load_contexts, simplex  # noqa: E402

LAMS = [0.0, 0.05, 0.1, 0.2, 0.4]
TRADEOFF = [0.3, 0.5, 0.7, 0.8, 0.9]
TAUS = [0.05, 0.1, 0.2, 0.3, 0.5]  # thresholds that turn graded relevance into binary aspect cover (rule swap)
# Context Bubble-style grid (tuning split): relevance (lexical tf or calibrated CE), overlap threshold delta,
# per-section budget share rho and weight eta of the section prior
BUBBLE_GRID = [(rel, d, rho, eta) for rel in ['tf', 'cal'] for d in [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
               for rho in [0.25, 0.5, 1.0] for eta in [0.0, 0.5, 1.0]]
# BESC-style grid (tuning split): aspect cover (label match; label or one of the aspect's terms; or calibrated aspect
# relevance >= threshold), the number P of top candidates it selects from (BESC: 10 for 6 chunks; 0: the whole pool)
# and the weight of the aspect-overlap penalty, which BESC sets per query type without reporting it
BESC_GRID = [(cv, p, wa) for cv in ['lex', 'lexterms', 'cal0.1', 'cal0.2', 'cal0.3', 'cal0.5'] for p in [12, 15, 17, 20, 30, 0]
             for wa in [0.0, 0.5, 1.0]]


def words_of(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def bubble_scores(rel, cands, title_terms, text, ctx, tv, tlen, page_of, relt):
    """Eq. 8 of Context Bubble: (relevance + eta * section prior) * length penalty, returned as the parts.
    relevance: term frequency of the title terms (Eq. 5, scaled to [0, 1]) or the calibrated title relevance;
    section prior: max(0, cos(section title, requirement title)); length penalty 1 / (1 + t / median t)."""
    if rel == 'tf':
        r = np.array([sum(1 for w in words_of(text[u]) if w in title_terms) for u in cands], dtype=np.float64)
        r = r / r.max() if r.max() > 0 else r
    else:
        r = np.asarray(relt, dtype=np.float64)
    ix = [ctx.idx.get(u) for u in cands]
    if tv is not None and ctx.sec_vec.shape[0]:
        pi = np.array([max(0.0, float(ctx.sec_vec[i] @ tv)) if i is not None else 0.0 for i in ix])
    else:
        pi = np.zeros(len(cands))
    L = np.array([tlen[u] for u in cands])
    lp = 1.0 / (1.0 + L / np.median(L))
    bucket = [ctx.section[i] if i is not None and ctx.section[i] else f'page{page_of[u]}' for i, u in zip(ix, cands)]
    return r, pi, lp, L, bucket


def content_grams(text, stop):
    """Normalised word string and the set of content-word unigrams and bigrams (consecutive after stop-word removal)."""
    ws = words_of(text)
    cw = [x for x in ws if x not in stop and len(x) > 1]
    return ' ' + ' '.join(ws) + ' ', set(zip(cw, cw[1:])) | {(x,) for x in cw}


def label_cover(labels, grams, stop, terms=None):
    """BESC's aspect match (its Eq. 2) adapted to English: the normalised label occurs in the chunk, or at least half of
    the label's content-word bigrams (unigrams for a one-word label) occur in it. With terms (one list per aspect), a
    chunk also covers an aspect when one of its terms occurs as a phrase. grams: content_grams of each chunk."""
    out = np.zeros((len(grams), len(labels)), dtype=bool)
    for j, lab in enumerate(labels):
        ws = words_of(lab)
        cw = [x for x in ws if x not in stop and len(x) > 1]
        g = set(zip(cw, cw[1:])) if len(cw) > 1 else {(x,) for x in cw}
        phrases = [' ' + ' '.join(ws) + ' '] if ws else []
        if terms is not None:
            phrases += [' ' + ' '.join(words_of(t)) + ' ' for t in terms[j] if words_of(t)]
        for i, (norm, big) in enumerate(grams):
            out[i, j] = any(ph in norm for ph in phrases) or (bool(g) and len(g & big) / len(g) >= 0.5)
    return out


def load_pools(out, corpus, variant):
    P = {}
    for f in sorted(glob.glob(f'{out}/pools/{corpus}_{variant}.*.pkl')):
        P.update(pickle.load(open(f, 'rb')))
    return P


def drop_added(rec):
    """Undo score_pools.py --add-gold: the record as it would be without the appended gold-page chunks."""
    add = set(rec.get('added') or [])
    if not add:
        return rec
    keep = [i for i, u in enumerate(rec['pool']) if u not in add]
    title_list = set(rec['hybrid'])
    return dict(rec, pool=[rec['pool'][i] for i in keep], ce_asp=rec['ce_asp'][:, keep], added=[],
                ce_title={u: v for u, v in rec['ce_title'].items() if u not in add or u in title_list})


def drop_uids(rec, bad):
    """The record without the chunks in bad (the pages that the index audit found to be content indices)."""
    keep = [i for i, u in enumerate(rec['pool']) if u not in bad]
    out = dict(rec, pool=[rec['pool'][i] for i in keep], ce_asp=rec['ce_asp'][:, keep],
               ce_title={u: v for u, v in rec['ce_title'].items() if u not in bad})
    for k in ('bm25', 'dense', 'hybrid'):
        out[k] = [u for u in rec[k] if u not in bad]
    out['asp_hybrid'] = [[u for u in lst if u not in bad] for lst in rec.get('asp_hybrid') or []]
    return out


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def gold_of(r):
    return set(map(int, str(r.gold_pages).split()))


def rank_feats(rec, m, pool):
    """Rank features of every pool chunk: log(1 + rank) in each aspect's hybrid list (absent: log(1 + 2M)) and absence."""
    out = np.zeros((m, len(pool), 2), dtype=np.float64)
    for i in range(m):
        lst = rec['asp_hybrid'][i] if i < len(rec.get('asp_hybrid', [])) else []
        rk = {u: j for j, u in enumerate(lst)}
        miss = np.log1p(2 * max(1, len(lst)))
        out[i, :, 0] = [np.log1p(rk[u]) if u in rk else miss for u in pool]
        out[i, :, 1] = [0.0 if u in rk else 1.0 for u in pool]
    return out


def title_rank_feats(rec, uids):
    rk = {u: j for j, u in enumerate(rec['hybrid'])}
    miss = np.log1p(2 * max(1, len(rec['hybrid'])))
    return np.array([[np.log1p(rk[u]) if u in rk else miss, 0.0 if u in rk else 1.0] for u in uids])


def fit_platt(P, reqs, page_of, rel='ce'):
    """Logistic fit of P(the chunk's page is gold | CE logit [, hybrid rank]), for aspect and for title queries."""
    from sklearn.linear_model import LogisticRegression
    xa, ya, xt, yt = [], [], [], []
    for r in reqs.itertuples():
        rec, gold = P[r.rid], gold_of(r)
        y = np.array([page_of[u] in gold for u in rec['pool']])
        m = rec['ce_asp'].shape[0]
        F = rank_feats(rec, m, rec['pool']) if rel == 'ce+rank' else None
        for i, row in enumerate(rec['ce_asp']):
            xa.append(row[:, None] if F is None else np.column_stack([row, F[i]]))
            ya.append(y)
        tu = list(rec['ce_title'])
        ct = np.array([rec['ce_title'][u] for u in tu])[:, None]
        xt.append(ct if rel == 'ce' else np.column_stack([ct, title_rank_feats(rec, tu)]))
        yt += [page_of[u] in gold for u in tu]
    res = {}
    for name, x, y in [('aspect', np.concatenate(xa), np.concatenate(ya)), ('title', np.concatenate(xt), np.array(yt))]:
        lr = LogisticRegression(C=100.0, max_iter=1000).fit(x, y)
        res[name] = dict(a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]), coef=[float(v) for v in lr.coef_[0]],
                         n=int(len(y)), pos=float(y.mean()))
    res['rel'] = rel
    return res


def load_llm(path):
    """llm_relevance.py output -> {rid: {(uid, j): (p_yes, p_part)}}; j = -1 for the requirement, else the aspect."""
    d = pd.read_parquet(path)
    out = {}
    for rid, uid, j, py, pp in zip(d.rid, d.uid, d.j, d.p_yes, d.p_part):
        if py == py:
            out.setdefault(rid, {})[(uid, int(j))] = (float(py), float(pp))
    return out


def llm_mat(L, uids, rows_, om, fill):
    """LLM relevance p_yes + om * p_part of every uid for the judgment rows rows_ (aspect indices, -1: requirement);
    fill gives the value where the LLM gave no parsable answer."""
    out = np.array(fill, dtype=np.float64, copy=True).reshape(len(rows_), len(uids))
    for c, u in enumerate(uids):
        for i, j in enumerate(rows_):
            v = L.get((u, j))
            if v is not None:
                out[i, c] = v[0] + om * v[1]
    return out


def des_select(Y, rel, pages, k, dedup=False):
    """Decompose-Estimate-Select-style selection (Tu et al.): greedily add the chunk that covers the most aspects not
    yet covered (Y: binary aspects x chunks), ties broken by relevance rel; once no chunk covers a new aspect, add
    chunks by relevance (dedup: only from pages not yet selected)."""
    covered, S, used = np.zeros(Y.shape[0], dtype=bool), [], set()
    while len(S) < k:
        gain = (Y & ~covered[:, None]).sum(axis=0).astype(np.float64)
        gain[S] = -1.0
        if gain.max() <= 0:
            break
        best = max(np.flatnonzero(gain == gain.max()), key=lambda i: rel[i])
        S.append(int(best))
        covered |= Y[:, best]
        used.add(pages[best])
    for i in np.argsort(-rel, kind='stable'):
        if len(S) >= k:
            break
        if i in S or (dedup and pages[i] in used):
            continue
        S.append(int(i))
        used.add(pages[i])
    return S


def fit_platt_llm(P, reqs, llm, om=0.5):
    """Aspect calibration fitted on aspect-level labels: logistic fit of the LLM's judgment p_yes + om * p_part that
    the chunk supports the aspect, on the same features as fit_platt (CE logit and hybrid rank). Soft targets enter as
    a positive and a negative copy of every pair, weighted by the target and its complement."""
    from sklearn.linear_model import LogisticRegression
    xs, ys = [], []
    for r in reqs.itertuples():
        rec, L = P[r.rid], llm.get(r.rid)
        m = rec['ce_asp'].shape[0]
        if L is None or not m:
            continue
        F = rank_feats(rec, m, rec['pool'])
        Y = llm_mat(L, rec['pool'], list(range(m)), om, np.full((m, len(rec['pool'])), np.nan))
        for i in range(m):
            ok = ~np.isnan(Y[i])
            xs.append(np.column_stack([rec['ce_asp'][i], F[i]])[ok])
            ys.append(Y[i][ok])
    x, y = np.concatenate(xs), np.clip(np.concatenate(ys), 0, 1)
    lr = LogisticRegression(C=100.0, max_iter=2000).fit(np.vstack([x, x]), np.r_[np.ones(len(y)), np.zeros(len(y))],
                                                       sample_weight=np.r_[y, 1 - y])
    return dict(coef=[float(v) for v in lr.coef_[0]], b=float(lr.intercept_[0]), n=int(len(y)), pos=float(y.mean()), om=om)


def rrf_lists(lists, k=60):
    s = {}
    for lst in lists:
        for i, u in enumerate(lst):
            s[u] = s.get(u, 0.0) + 1.0 / (k + i + 1)
    return [u for u, _ in sorted(s.items(), key=lambda x: -x[1])]


def keep_aspects(rec, asp, J, M):
    """Keep the aspects J (indices, original order) and the pool that their lists and the title list retrieve, as if
    the decomposition had produced only these aspects."""
    ah = rec.get('asp_hybrid') or []
    allowed = set(rec['hybrid'][:M]).union(*[set(ah[j][:M]) for j in J if j < len(ah)])
    keep = [i for i, u in enumerate(rec['pool']) if u in allowed]
    rec2 = dict(rec, pool=[rec['pool'][i] for i in keep], ce_asp=rec['ce_asp'][J][:, keep],
                asp_hybrid=[ah[j] for j in J if j < len(ah)])
    return rec2, [asp[j] for j in J]


def truncate_aspects(rec, asp, m, M):
    """Keep the m highest-weighted aspects (original order) and the pool their lists and the title list retrieve."""
    n = min(len(asp), rec['ce_asp'].shape[0])
    return keep_aspects(rec, asp, sorted(sorted(range(n), key=lambda j: -asp[j]['w'])[:m]), M)


def title_pool(rec, M):
    """The pool without per-aspect retrieval: only the M chunks of the title's hybrid list, with every aspect kept."""
    top = set(rec['hybrid'][:M])
    keep = [i for i, u in enumerate(rec['pool']) if u in top]
    return dict(rec, pool=[rec['pool'][i] for i in keep], ce_asp=rec['ce_asp'][:, keep])


class Req:
    """Everything selection needs for one requirement: pool, calibrated relevance, weights, prior."""

    def __init__(self, r, rec, asp, pl, ctx, page_of, tlen, aux, w0=0.0, gamma=0.0):
        self.r, self.rec, self.asp = r, rec, asp
        self.pool = list(rec['pool'])
        m = min(len(asp), rec['ce_asp'].shape[0])
        self.asp = asp[:m]
        self.w = np.array([x['w'] for x in self.asp], dtype=np.float64)
        if m and self.w.sum() > 0:
            self.w = self.w / self.w.sum()
        a, b = pl['aspect']['a'], pl['aspect']['b']
        ctp = np.array([rec['ce_title'][u] for u in self.pool])
        if pl.get('rel', 'ce') == 'ce+rank':
            ca, cb = np.array(pl['aspect']['coef']), np.array(pl['title']['coef'])
            F = rank_feats(rec, m, self.pool)
            self.R = sigmoid(ca[0] * rec['ce_asp'][:m] + F @ ca[1:] + b)
            self.Rt = sigmoid(cb[0] * ctp + title_rank_feats(rec, self.pool) @ cb[1:] + pl['title']['b'])
        else:
            self.R = sigmoid(a * rec['ce_asp'][:m] + b)
            # title relevance of every pool chunk; optional gating (gamma) and title-as-aspect (w0)
            self.Rt = sigmoid(pl['title']['a'] * ctp + pl['title']['b'])
        self.Runcal = sigmoid(rec['ce_asp'][:m])
        if gamma > 0 and m:
            self.R = self.R ** (1 - gamma) * self.Rt[None, :] ** gamma
            self.Runcal = self.Runcal ** (1 - gamma) * sigmoid(np.array([rec['ce_title'][u] for u in self.pool]))[None, :] ** gamma
        self.R_asp, self.w_asp = self.R, self.w
        if w0 > 0 and m:
            self.R = np.vstack([self.Rt[None, :], self.R])
            self.Runcal = np.vstack([sigmoid(np.array([rec['ce_title'][u] for u in self.pool]))[None, :], self.Runcal])
            self.w = np.concatenate([[w0], (1 - w0) * self.w])
            self.asp = [dict(aspect=r.title or str(r.standard_id), type='qualitative', w=w0)] + list(self.asp)
        self.pages = np.array([page_of[u] for u in self.pool])
        self.length = np.array([tlen[u] for u in self.pool])
        self.ctx = ctx
        dim = ctx.sec_vec.shape[1]
        self.asp_vecs = np.stack([aux.get(x['aspect'], np.zeros(dim, dtype=np.float32)) for x in self.asp]) if m else np.zeros((0, dim))
        self.comp_full = ctx.prior_components(self.pool, self.R, self.w, self.asp, self.asp_vecs) if m else None

    def pi(self, beta, uids=None):
        uids = self.pool if uids is None else uids
        ix = [self.ctx.idx[u] for u in uids]
        c = self.comp_full
        return beta[0] * c['aff'][ix] + beta[1] * c['ppr'][ix] + beta[2] * c['num'][ix]


def robust_rows(a, r, rec, asp, q, pl, ctxs, page_of, tlen, aux, b, lam, K, cal, mean_na, row, rows, base, recall):
    """Robustness of ICER without re-retrieval (rows rob_*), all at the selected lambda and beta.
    drop_top / drop{0.25,0.5}_s{seed}: the decomposition without its highest-weighted aspect, or without a random
      25 or 50% of the aspects (at least one dropped, one kept), and without the candidates that only their lists
      retrieve; *_pool: the PCov of that smaller pool.
    noise{sigma}_s{seed}: Gaussian noise of standard deviation sigma on the logit of the aspect relevance (and the
      prior's seed), a less reliable relevance.
    titlepool, titlepool_cal_dedup, fullpool_cal_dedup: ICER's objective and the calibrated title relevance with
      page deduplication, on the title list alone (no per-aspect retrieval) and on ICER's pool.
    k{5,15,20,30}_{icer,hybrid_dedup,cal_dedup}: other cardinality budgets.
    kasp_{icer,hybrid_dedup,cal_dedup}: k proportional to the number of aspects, k_q = K m_q / mean m (3 to 3K).
    simple: uniform aspect weights and no numeric match."""
    seed_of = zlib.crc32(r.rid.encode())

    def icer_on(rec_, asp_, tag, noise=0.0, seed=0, pool_row=False):
        q_ = Req(r, rec_, asp_, pl, ctxs[r.report], page_of, tlen, aux, w0=a.w0, gamma=a.gamma)
        if pool_row:
            rows.append({**base, 'method': f'rob_{tag}_pool', 'pcov': recall(rec_['pool']), 'n_sel': len(rec_['pool'])})
        if not q_.R.shape[0] or not len(q_.pool):
            return None
        if noise > 0:
            rng = np.random.default_rng([seed, seed_of])
            Rc = np.clip(q_.R, 1e-6, 1 - 1e-6)
            q_.R = sigmoid(np.log(Rc / (1 - Rc)) + noise * rng.standard_normal(Rc.shape))
            q_.comp_full = q_.ctx.prior_components(q_.pool, q_.R, q_.w, q_.asp, q_.asp_vecs)
        S, v = greedy(Coverage(q_.R, q_.pages, q_.w, pi=q_.pi(b), lam=lam), k=K)
        row(f'rob_{tag}', [q_.pool[i] for i in S], F=v)
        return q_

    n_a = q.R_asp.shape[0]
    by_w = sorted(range(n_a), key=lambda j: -asp[j]['w'])
    icer_on(*keep_aspects(rec, asp, sorted(by_w[1:]) if n_a > 1 else list(range(n_a)), a.M), 'drop_top', pool_row=True)
    for frac in (0.25, 0.5):
        nd = min(n_a - 1, max(1, int(round(frac * n_a)))) if n_a > 1 else 0
        for s in range(3):
            J = sorted(np.random.default_rng([s, seed_of]).choice(n_a, n_a - nd, replace=False).tolist())
            icer_on(*keep_aspects(rec, asp, J, a.M), f'drop{frac}_s{s}', pool_row=True)
    for sg in (0.5, 1.0, 2.0):
        for s in range(2):
            icer_on(rec, asp, f'noise{sg}_s{s}', noise=sg, seed=s)
    qt = icer_on(title_pool(rec, a.M), asp, 'titlepool', pool_row=True)
    if qt is not None:
        S, _ = greedy(Coverage(qt.Rt[None, :], qt.pages, np.ones(1)), k=K)
        row('rob_titlepool_cal_dedup', [qt.pool[i] for i in S])
    pool, pages = q.pool, q.pages
    S, _ = greedy(Coverage(q.Rt[None, :], pages, np.ones(1)), k=K)
    row('rob_fullpool_cal_dedup', [pool[i] for i in S])
    hyb = rec['hybrid']

    def dd_k(lst, kk):
        return [lst[i] for i in dedup_rank(range(len(lst)), [page_of[u] for u in lst], kk)]

    F = Coverage(q.R, pages, q.w, pi=q.pi(b), lam=lam)
    kq = int(np.clip(round(K * n_a / mean_na), 3, 3 * K)) if n_a else K
    for kk, tag in [(5, 'k5'), (15, 'k15'), (20, 'k20'), (30, 'k30'), (kq, 'kasp')]:
        S, _ = greedy(F, k=kk)
        row(f'rob_{tag}_icer', [pool[i] for i in S], k_q=kk)
        row(f'rob_{tag}_hybrid_dedup', dd_k(hyb, kk), k_q=kk)
        row(f'rob_{tag}_cal_dedup', dd_k(cal, kk), k_q=kk)
    bb = (b[0], b[1], 0.0)
    bb = tuple(x / sum(bb) for x in bb) if sum(bb) > 0 else bb
    wu = np.full(len(q.w), 1 / len(q.w))
    S, _ = greedy(Coverage(q.R, pages, wu, pi=q.pi(bb), lam=lam), k=K)
    row('rob_simple', [pool[i] for i in S])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--aspects', required=True)
    ap.add_argument('--unit-mode', default='std')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--B', type=int, default=4096)
    ap.add_argument('--platt', default=None)
    ap.add_argument('--fit-platt', action='store_true')
    ap.add_argument('--grid', action='store_true')
    ap.add_argument('--tag', default='main')
    ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--beta', default='0,0.5,0.5')
    ap.add_argument('--mmr-lam', type=float, default=0.7)
    ap.add_argument('--xquad-lam', type=float, default=0.5)
    ap.add_argument('--w0', type=float, default=0.0)
    ap.add_argument('--gamma', type=float, default=0.0)
    ap.add_argument('--rel', default='ce', choices=['ce', 'ce+rank'])
    ap.add_argument('--tier', default='text', choices=['text', 'pdf'])
    ap.add_argument('--max-asp', type=int, default=0, help='keep the m highest-weighted aspects and their candidates (sensitivity)')
    ap.add_argument('--M', type=int, default=30, help='candidates per query list, as in score_pools')
    ap.add_argument('--surrogate', action='store_true', help='score every selected set under the frozen objective (fidelity check)')
    ap.add_argument('--dump-sel', default='', help='comma-separated methods whose selected uids are saved (prefix match)')
    ap.add_argument('--index-reqs', action='store_true', help='evaluate the index-only requirements (pools with _idx)')
    ap.add_argument('--drop-added', action='store_true', help='remove the chunks appended by score_pools.py --add-gold')
    ap.add_argument('--bubble', default='cal,1.01,1.0,0.0', help='Context Bubble-style setting: relevance (tf or cal),delta (1.01: no overlap gate),rho (1: no per-section budget),eta (section-prior weight); default: selected on tune with --tok-file')
    ap.add_argument('--bubble-grid', action='store_true', help='evaluate every setting of BUBBLE_GRID (tuning split)')
    ap.add_argument('--besc', default='lex,12,0.5', help='BESC-style setting: cover (lex: label match; lexterms: label or term match; calN: calibrated aspect relevance >= N),P (top candidates; 0: all),w_asp (aspect-overlap penalty weight)')
    ap.add_argument('--tok-file', default='', help='parquet with uid, ntok: the reader tokenizer\'s counts replace characters / 4 in every token budget')
    ap.add_argument('--besc-grid', action='store_true', help='evaluate every setting of BESC_GRID (tuning split)')
    ap.add_argument('--run-aware', action='store_true', help='also evaluate single requirement-level relevance and the '
                    'location-aware objectives (MixCoverage over page blocks and sections; Section S11)')
    ap.add_argument('--llm-rel', default='', help='llm_relevance.py output: LLM-relevance variants of ICER and baselines, '
                    'and aspect coverage of every set judged by the LLM (aspcov, aspcov_soft, judged)')
    ap.add_argument('--fit-asp-llm', action='store_true', help='fit the aspect calibration on the LLM aspect judgments '
                    '(--llm-rel) and save it as platt_{corpus}_{variant}_aspllm.json')
    ap.add_argument('--exclude-pages', default='', help='CSV (report, page) of further content-index pages: removed '
                    'from the candidates, the structure prior and the gold pages (index-audit robustness check)')
    ap.add_argument('--robust', action='store_true', help='robustness rows rob_*: ICER (R=0) without the highest-weighted '
                    'aspect or a random 25 or 50%% of the aspects (with their candidates), with noise on the logit of its '
                    'relevance, on the title list as pool, at k in {5, 15, 20, 30}, at a budget proportional to the '
                    'number of aspects (mean k), and with uniform weights and no numeric match')
    ap.add_argument('--limit', type=int, default=0, help='first N requirements only (smoke test)')
    ap.add_argument('--asp-llm-platt', default='', help='aspect calibration fitted with --fit-asp-llm: variant icer_aspllm')
    a = ap.parse_args()
    O, K = a.out, a.k
    corpus = pd.read_parquet(f'{O}/corpus/{a.corpus}.parquet')
    page_of = dict(zip(corpus.uid, corpus.page))
    # token length of each chunk for the token budget: characters / 4, or the reader's exact counts (--tok-file)
    tlen = {u: n / 4.0 for u, n in zip(corpus.uid, corpus.n_char)}
    if a.tok_file:
        tf = pd.read_parquet(a.tok_file)
        tlen = {**tlen, **{u: float(n) for u, n in zip(tf.uid, tf.ntok) if u in tlen}}
    text = dict(zip(corpus.uid, corpus.text))
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    pos = {u: i for i, u in enumerate(corpus.uid)}
    emb = np.load(f'{O}/emb/{a.corpus}_bge-m3.npy').astype(np.float32)
    aux = pickle.load(open(f'{O}/emb/aux_bge-m3.pkl', 'rb'))
    reqs = pd.read_parquet(f'{O}/reqs.parquet')
    reqs = reqs[(reqs.corpus == a.corpus) & (reqs.index_only == a.index_reqs)]
    if a.index_reqs:  # gold pages with content-index pages kept (index_gold.py)
        ig = pd.read_csv(f'{O}/index_gold.csv').set_index('query_id')
        reqs = reqs[reqs.query_id.isin(ig.index)].copy()
        for col in ['gold_pages', 'n_gold', 'delta']:
            reqs[col] = reqs.query_id.map(ig[col]).to_numpy()
    P = load_pools(O, a.corpus, a.variant + ('_idx' if a.index_reqs else ''))
    if a.drop_added:
        P = {k: drop_added(v) for k, v in P.items()}
    if a.exclude_pages:
        ex = pd.read_csv(a.exclude_pages)
        exs = set(zip(ex.report, ex.page.astype(int)))
        bad = {u for u, rp, pg in zip(corpus.uid, corpus.report, corpus.page) if (rp, int(pg)) in exs}
        corpus.loc[corpus.uid.isin(bad), 'is_index'] = True  # also out of the structure-prior graph
        P = {k: drop_uids(v, bad) for k, v in P.items()}
        reqs = reqs.copy()
        reqs['gold_pages'] = [' '.join(x for x in str(g).split() if (rp, int(x)) not in exs)
                              for g, rp in zip(reqs.gold_pages, reqs.report)]
        n0 = len(reqs)
        reqs = reqs[reqs.gold_pages.str.len() > 0].copy()
        gp = [sorted(map(int, g.split())) for g in reqs.gold_pages]
        reqs['n_gold'] = [len(g) for g in gp]
        reqs['delta'] = [1 + sum(b - a_ > 1 for a_, b in zip(g, g[1:])) for g in gp]  # runs of consecutive pages
        print(f'--exclude-pages: {len(exs)} pages, {len(bad)} chunks removed; {n0 - len(reqs)} requirements left '
              'without gold pages')
    reqs = reqs[reqs.rid.isin(P)]
    if a.limit:
        reqs = reqs.head(a.limit)
    aspects = json.load(open(f'{O}/{a.aspects}'))
    # mean number of aspects over the requirements with aspects (no labels): the budget of rob_kasp_* averages K
    n_asp = [min(len(aspects.get(f'TITLE|{r.standard_id}|{r.title}' if a.unit_mode == 'title' else r.unit) or []),
                 P[r.rid]['ce_asp'].shape[0]) for r in reqs.itertuples()]
    mean_na = float(np.mean([x for x in n_asp if x > 0])) if any(n_asp) else 1.0
    if a.fit_platt:
        pl = fit_platt(P, reqs, page_of, a.rel)
        json.dump(pl, open(f'{O}/platt_{a.corpus}_{a.variant}{"_rank" if a.rel != "ce" else ""}.json', 'w'), indent=1)
        print('platt', pl)
    else:
        pl = json.load(open(f'{O}/{a.platt}'))
    llm = load_llm(a.llm_rel) if a.llm_rel else {}
    if a.fit_asp_llm:
        pla = fit_platt_llm(P, reqs, llm)
        json.dump(pla, open(f'{O}/platt_{a.corpus}_{a.variant}_aspllm.json', 'w'), indent=1)
        print('aspect calibration on LLM labels', pla)
    pla = json.load(open(f'{O}/{a.asp_llm_platt}')) if a.asp_llm_platt else None
    ctxs = load_contexts(O, a.corpus, corpus, aux, a.tier)
    if a.index_reqs:  # index pages are part of the corpus here: rebuild contexts with them
        from icer.prior import ReportCtx
        sp = pd.read_parquet(f'{O}/sections/{a.corpus}_pages.parquet')
        ctxs = {rep: ReportCtx(g, sp[sp.report == rep], [], aux) for rep, g in corpus.groupby('report')}
    lams = LAMS if a.grid else [a.lam]
    betas = simplex(0.25) if a.grid else [tuple(float(x) for x in a.beta.split(','))]
    mls = TRADEOFF if a.grid else [a.mmr_lam]
    xls = TRADEOFF if a.grid else [a.xquad_lam]
    rows, t0 = [], time.time()
    dump, sels = [d for d in a.dump_sel.split(',') if d], {}
    grams = {}  # content_grams of each chunk, for the BESC-style label match
    surr = []
    for r in reqs.itertuples():
        rec = P[r.rid]
        gold = gold_of(r)
        unit = f'TITLE|{r.standard_id}|{r.title}' if a.unit_mode == 'title' else r.unit
        asp = aspects.get(unit) or []
        base = dict(rid=r.rid, report=r.report, split=r.split, delta=r.delta, n_gold=r.n_gold, topic=r.topic)
        cur = {}
        L = llm.get(r.rid) if llm else None
        m_l = min(len(asp), rec['ce_asp'].shape[0])

        def asp_cover(sel):
            """Share of aspects that a chunk of sel supports by the LLM's judgment (p_yes >= 0.5), its soft version
            1 - prod (1 - p_yes), and the share of selected chunks with a judgment (unjudged chunks count as 0)."""
            us = list(dict.fromkeys(sel))
            if L is None or not m_l or not us:
                return {}
            Y = llm_mat(L, us, list(range(m_l)), 0.0, np.zeros((m_l, len(us))))  # p_yes
            return dict(aspcov=float((Y.max(axis=1) >= 0.5).mean()), aspcov_soft=float((1 - np.prod(1 - Y, axis=1)).mean()),
                        judged=float(np.mean([(u, -1) in L for u in us])))

        def row(method, sel, ranked=None, **extra):
            if 'tokens' not in extra:  # tokens of the selected chunks (characters / 4, or exact with --tok-file)
                extra['tokens'] = float(sum(tlen[u] for u in sel))
            m = set_metrics([page_of[u] for u in sel], None if ranked is None else [page_of[u] for u in ranked], gold, len(sel))
            rows.append({**base, 'method': method, **m, **asp_cover(sel), **extra})
            cur[method] = (list(sel), m['pcov'])
            if dump and any(method.startswith(d) for d in dump):
                sels.setdefault(r.rid, {})[method] = dict(sel=list(sel), **{k: v for k, v in extra.items() if k in ('wcov', 'F')})

        def dd(lst):
            return [lst[i] for i in dedup_rank(range(len(lst)), [page_of[u] for u in lst], K)]

        for name in ['bm25', 'dense', 'hybrid']:
            lst = rec[name]
            row(name, lst[:K], lst)
            row(name + '_dedup', dd(lst), lst)
        ct = rec['ce_title']
        ce_rank = sorted(rec['hybrid'], key=lambda u: -ct[u])
        row('hybrid_ce', ce_rank[:K], ce_rank)
        row('hybrid_ce_dedup', dd(ce_rank), ce_rank)
        cta = np.array([ct[u] for u in ce_rank])
        if pl.get('rel', 'ce') == 'ce+rank':  # same calibrated title relevance as ICER
            cbt = np.array(pl['title']['coef'])
            relt = sigmoid(cbt[0] * cta + title_rank_feats(rec, ce_rank) @ cbt[1:] + pl['title']['b'])
        else:
            relt = sigmoid(pl['title']['a'] * cta + pl['title']['b'])
        E = emb[[pos[u] for u in ce_rank]]
        for ml in mls:
            row(f'mmr_{ml}', [ce_rank[i] for i in mmr(relt, E, K, ml)], ce_rank)
        cal = [ce_rank[i] for i in np.argsort(-relt, kind='stable')]  # Hybrid+CE ranked by ICER's calibrated relevance
        row('hybrid_ce_cal', cal[:K], cal)
        row('hybrid_ce_cal_dedup', dd(cal), cal)
        # token budget: rankers filled to B, MMR until B, AdaGReS
        Lr = np.array([tlen[u] for u in ce_rank])
        ddo = dedup_rank(range(len(ce_rank)), [page_of[u] for u in ce_rank], len(ce_rank))
        row('tok_hybrid_ce', [ce_rank[i] for i in fill_budget(range(len(ce_rank)), Lr, a.B)])
        row('tok_hybrid_ce_dedup', [ce_rank[i] for i in fill_budget(ddo, Lr, a.B)])
        hyb0 = rec['hybrid']
        row('tok_hybrid_dedup', [hyb0[i] for i in fill_budget(dedup_rank(range(len(hyb0)), [page_of[u] for u in hyb0], len(hyb0)),
                                                             np.array([tlen[u] for u in hyb0]), a.B)])
        ml = mls[len(mls) // 2] if a.grid else a.mmr_lam
        row(f'tok_mmr_{ml}', [ce_rank[i] for i in fill_budget(mmr(relt, E, len(ce_rank), ml), Lr, a.B)])
        row('tok_hybrid_ce_cal_dedup', [cal[i] for i in fill_budget(dedup_rank(range(len(cal)), [page_of[u] for u in cal], len(cal)),
                                                                   np.array([tlen[u] for u in cal]), a.B)])
        tv = aux.get(r.title or str(r.standard_id))
        # Context Bubble-style: the Hybrid+CE candidates, score of Eq. 8, gates of Eqs. 10-16, budget B
        terms = {w for w in words_of(f'{r.standard_id} {r.title}') if w not in ENGLISH_STOP_WORDS and len(w) > 1}
        wsets = [set(words_of(text[u])) for u in ce_rank]
        parts = {rel: bubble_scores(rel, ce_rank, terms, text, ctxs[r.report], tv, tlen, page_of, relt) for rel in ['tf', 'cal']}
        rel0, d0, rho0, eta0 = a.bubble.split(',')
        for rel, d, rho, eta in (BUBBLE_GRID if a.bubble_grid else [(rel0, float(d0), float(rho0), float(eta0))]):
            rr, pi, lp, Lb, bucket = parts[rel]
            Sb = context_bubble((rr + eta * pi) * lp, wsets, bucket, Lb, a.B, delta=d, rho=rho)
            name = f'tok_bubble_{rel}_d{d}_r{rho}_e{eta}' if a.bubble_grid else 'tok_bubble'
            row(name, [ce_rank[i] for i in Sb], tokens=float(Lb[Sb].sum()))
        if tv is not None:
            hyb = rec['hybrid']
            Eh = emb[[pos[u] for u in hyb]]
            Sg, bt = adagres(np.clip(Eh @ tv, 0, None), Eh, np.array([tlen[u] for u in hyb]), a.B)
            row('tok_adagres', [hyb[i] for i in Sg], beta=bt)
        # Decomposition + RRF over the sub-queries (and the title), as in RAG-Fusion
        if rec.get('asp_hybrid'):
            fused = rrf_lists([rec['hybrid']] + rec['asp_hybrid'])
            row('decomp_rrf', fused[:K], fused)
            row('decomp_rrf_dedup', dd(fused), fused)
        recall = (lambda us: len({page_of[u] for u in us} & gold) / len(gold) if gold else np.nan)
        rows.append({**base, 'method': 'pool', 'pcov': recall(rec['pool']), 'n_sel': len(rec['pool'])})
        rows.append({**base, 'method': 'bm25_top50', 'pcov': recall(rec['bm25'][:50])})
        if not asp or rec['ce_asp'].shape[0] == 0:
            continue
        if a.max_asp and min(len(asp), rec['ce_asp'].shape[0]) > a.max_asp:
            rec, asp = truncate_aspects(rec, asp, a.max_asp, a.M)
        t_req = time.perf_counter()  # calibration, prior and aspect weights: part of ICER's online selection cost
        q = Req(r, rec, asp, pl, ctxs[r.report], page_of, tlen, aux, w0=a.w0, gamma=a.gamma)
        t_req = time.perf_counter() - t_req
        pool, R, w, pages = q.pool, q.R, q.w, q.pages
        relq = np.asarray(q.Rt)
        for xl in xls:
            row(f'xquad_{xl}', [pool[i] for i in xquad(relq, q.R_asp, q.w_asp, K, xl)])
        # BESC-style: the pool in calibrated title-relevance order, the top P candidates, aspect cover by label match or
        # thresholded calibrated aspect relevance, greedy aspect coverage minus section and aspect redundancy
        order = np.argsort(-relq, kind='stable')
        ctx = ctxs[r.report]
        bk_all = [ctx.section[ctx.idx[u]] if u in ctx.idx and ctx.section[ctx.idx[u]] else f'page{page_of[u]}' for u in pool]
        cv0, p0, wa0 = a.besc.split(',')
        settings = BESC_GRID if a.besc_grid else [(cv0, int(p0), float(wa0))]
        lexc = {}
        if any(cv.startswith('lex') for cv, _, _ in settings):
            for u in pool:
                if u not in grams:
                    grams[u] = content_grams(text[u], ENGLISH_STOP_WORDS)
            aa = asp[:q.R_asp.shape[0]]
            gp = [grams[u] for u in pool]
            lexc['lex'] = label_cover([x['aspect'] for x in aa], gp, ENGLISH_STOP_WORDS)
            lexc['lexterms'] = label_cover([x['aspect'] for x in aa], gp, ENGLISH_STOP_WORDS, [x.get('terms') or [] for x in aa])
        for cv, p, wa in settings:
            ix = order[:p] if p else order
            cov = lexc[cv][ix] if cv.startswith('lex') else (q.R_asp[:, ix].T >= float(cv[3:]))
            bk = [bk_all[i] for i in ix]
            row(f'besc_{cv}_p{p}_a{wa}' if a.besc_grid else 'besc', [pool[ix[i]] for i in besc(cov, bk, k=K, w_asp=wa)])
            if not a.besc_grid:
                Sb = besc(cov, bk, B=a.B, length=q.length[ix], w_asp=wa)
                row('tok_besc', [pool[ix[i]] for i in Sb], tokens=float(q.length[ix][Sb].sum()))
        row('topk_aspect_rel', [pool[i] for i in topk(w @ R, K)])
        wu = np.full(len(w), 1 / len(w))
        for mode in ['page', 'chunk', 'fl']:
            F = Coverage(R, pages, w, mode=mode)
            S, v = greedy(F, k=K)
            row(f'cov_{mode}', [pool[i] for i in S], F=v, cert=certificate(F, S, K) if mode == 'page' else np.nan,
                wcov=float(w @ F.cov(F.state(S))))
        S, _ = greedy(Coverage(R, pages, wu), k=K)
        row('cov_page_uniform', [pool[i] for i in S])
        S, _ = greedy(Coverage(q.Runcal, pages, w), k=K)
        row('cov_page_uncal', [pool[i] for i in S])
        S, v = greedy(Coverage(R, pages, w), B=a.B, length=q.length, rule='ratio')
        row('cov_page_tok', [pool[i] for i in S], F=v, tokens=float(q.length[S].sum()))
        for lam in lams:
            for b in betas:
                if lam == 0 and b != betas[0]:
                    continue
                t_sel = time.perf_counter()
                F = Coverage(R, pages, w, pi=q.pi(b), lam=lam)
                S, v = greedy(F, k=K)
                t_sel = time.perf_counter() - t_sel
                row(f'icer0_l{lam}_b{b[0]}-{b[1]}-{b[2]}', [pool[i] for i in S], F=v, wcov=float(w @ F.cov(F.state(S))),
                    cert=certificate(F, S, K) if not a.grid else np.nan, sel_ms=1000 * (t_req + t_sel))
        if not a.grid:  # one-component ablations of ICER (R=0) at the selected lambda and beta
            lam, b = lams[0], betas[0]
            Fp = Coverage(R, pages, w)

            def abl(name, R_=R, w_=w, mode='page', beta=b, lam_=lam, tok=False, rule='ratio'):
                F = Coverage(R_, pages, w_, pi=q.pi(beta), lam=lam_, mode=mode)
                info = {}
                S, v = greedy(F, B=a.B, length=q.length, rule=rule, info=info) if tok else greedy(F, k=K)
                row(f'abl_{name}', [pool[i] for i in S], F=v, wcov=float(w @ Fp.cov(Fp.state(S))),
                    tokens=float(q.length[S].sum()), prefix=info.get('prefix', np.nan))
            abl('full')
            abl('uniform', w_=wu)
            abl('uncal', R_=q.Runcal)
            abl('chunk', mode='chunk')
            abl('fl', mode='fl')
            abl('tok', tok=True)
            abl('tok_celf', tok=True, rule='celf')
            abl('tok_gain', tok=True, rule='gain')
            abl('noprior', lam_=0.0)
            for eta in (0.25, 0.5, 0.75, 1.0):  # independence of pages: noisy-or (eta 0, ICER) to max over pages (1)
                Fd = MixCoverage(R, pages, pages, w, pi=q.pi(b), lam=lam, eta=eta, mode='fl')
                S, v = greedy(Fd, k=K)
                row(f'abl_dep_e{eta}', [pool[i] for i in S], F=v, wcov=float(w @ Fp.cov(Fp.state(S))))

            def rule_swap(pre, Ra_, rel_, ordr):
                """The same aspects, relevance and pool under binary set rules: the relevance thresholded at tau as
                aspect cover, selected by the DES-style count (ties by rel_, with and without page dedup), by ICER's
                objective and by the BESC-style greedy over the top p candidates in ordr."""
                for tau in TAUS:
                    Yb = Ra_ >= tau
                    for dd_ in (False, True):
                        row(f'{pre}des{"_dedup" if dd_ else ""}_t{tau}', [pool[i] for i in des_select(Yb, rel_, pages, K, dd_)])
                    abl(f'{pre}bin_t{tau}', R_=Yb.astype(np.float64), w_=q.w_asp)
                    for p in (20, 0):
                        ix = ordr[:p] if p else ordr
                        row(f'{pre}besc_t{tau}_p{p}', [pool[ix[i]] for i in besc(Yb[:, ix].T, [bk_all[i] for i in ix], k=K,
                                                                                    w_asp=float(wa0))])
            if q.R_asp.shape[0]:
                rule_swap('sw_', q.R_asp, relq, order)
                # cover that needs no calibration: a chunk covers an aspect if it is among the aspect's r best chunks
                # by the raw cross-encoder score
                ca = np.asarray(rec['ce_asp'][:q.R_asp.shape[0]])
                rk = np.argsort(np.argsort(-ca, axis=1, kind='stable'), axis=1, kind='stable')
                for rr in (1, 2, 3, 5):
                    Yr = rk < rr
                    for dd_ in (False, True):
                        row(f'sw_desr{"_dedup" if dd_ else ""}_r{rr}', [pool[i] for i in des_select(Yr, relq, pages, K, dd_)])
                    for p in (20, 0):
                        ix = order[:p] if p else order
                        row(f'sw_bescr_r{rr}_p{p}', [pool[ix[i]] for i in besc(Yr[:, ix].T, [bk_all[i] for i in ix], k=K,
                                                                                  w_asp=float(wa0))])
            for j, nm in enumerate(['no_aff', 'no_ppr', 'no_num']):
                bb = [0.0 if i == j else x for i, x in enumerate(b)]
                abl(nm, beta=tuple(x / sum(bb) for x in bb) if sum(bb) > 0 else bb)
            if a.robust:
                robust_rows(a, r, rec, asp, q, pl, ctxs, page_of, tlen, aux, b, lam, K, cal, mean_na, row, rows, base,
                            recall)
            if a.run_aware:  # one requirement-level relevance instead of the aspects; location-aware objectives
                abl('single', R_=q.Rt[None, :], w_=np.ones(1))
                abl('single_noprior', R_=q.Rt[None, :], w_=np.ones(1), lam_=0.0)
                for gname in ['b2', 'b3', 'b5', 'b10', 'sec']:
                    grp = np.array(bk_all) if gname == 'sec' else pages // int(gname[1:])
                    for eta in (0.25, 0.5, 1.0):
                        Fm = MixCoverage(R, pages, grp, w, pi=q.pi(b), lam=lam, eta=eta)
                        S, v = greedy(Fm, k=K)
                        row(f'abl_mix_{gname}_e{eta}', [pool[i] for i in S], F=v, wcov=float(w @ Fp.cov(Fp.state(S))))
            if pla is not None:  # aspect calibration fitted on the LLM's aspect judgments (tuning split)
                m_ = q.R_asp.shape[0]
                Ra = sigmoid(np.array(pla['coef'][0]) * rec['ce_asp'][:m_]
                             + rank_feats(rec, m_, pool) @ np.array(pla['coef'][1:]) + pla['b'])
                if a.gamma > 0:
                    Ra = Ra ** (1 - a.gamma) * q.Rt[None, :] ** a.gamma
                abl('aspllm', R_=Ra)
            if L is not None and q.R_asp.shape[0]:  # the LLM's judgments as relevance (offline: one call per pool chunk)
                m_ = q.R_asp.shape[0]
                cand = sorted(dict.fromkeys(list(pool) + list(rec['hybrid'])), key=lambda u: -ct[u])
                for om in (0.0, 0.5):
                    Ra = llm_mat(L, pool, list(range(m_)), om, q.R_asp)
                    Rtl = llm_mat(L, pool, [-1], om, q.Rt[None, :])[0]
                    Rg = Ra ** (1 - a.gamma) * Rtl[None, :] ** a.gamma if a.gamma > 0 else Ra
                    abl(f'llm_o{om}', R_=Rg)
                    abl(f'llm_nogate_o{om}', R_=Ra)
                    abl(f'llm_geo_o{om}', R_=np.sqrt(q.R_asp * Rg))
                    if om == 0.5:  # rule swap with the relevance of ICER+LLM (geometric mean with the gated judgment)
                        Rl, rl = np.sqrt(q.R_asp * Rg), np.sqrt(relq * Rtl)
                        abl('swl_chunk', R_=Rl, w_=q.w_asp, mode='chunk')
                        abl('swl_fl', R_=Rl, w_=q.w_asp, mode='fl')
                        abl('swl_noprior', R_=Rl, w_=q.w_asp, lam_=0.0)
                        row('swl_topk', [pool[i] for i in topk(q.w_asp @ Rl, K)])
                        for xl in TRADEOFF:
                            row(f'swl_xquad_{xl}', [pool[i] for i in xquad(rl, Rl, q.w_asp, K, xl)])
                        rule_swap('swl_', Rl, rl, np.argsort(-rl, kind='stable'))
                    abl(f'llm_single_o{om}', R_=Rtl[None, :], w_=np.ones(1))
                    st = llm_mat(L, cand, [-1], om, np.zeros((1, len(cand))))[0]
                    lr_ = [cand[i] for i in np.argsort(-st, kind='stable')]
                    row(f'llm_title_o{om}', lr_[:K], lr_)
                    row(f'llm_title_dedup_o{om}', dd(lr_), lr_)
                    if om == 0.0:  # DES-style: binary coverage from the same judgments (p_yes >= 0.5), counted
                        Yb = llm_mat(L, pool, list(range(m_)), 0.0, np.zeros((m_, len(pool)))) >= 0.5
                        for dd_ in (False, True):
                            row('des_llm' + ('_dedup' if dd_ else ''), [pool[i] for i in des_select(Yb, Rtl, pages, K, dd_)])
        if a.surrogate:  # every set of this requirement under the frozen objective; chunks outside the pool count as 0
            idx = {u: i for i, u in enumerate(pool)}
            Fs = Coverage(R, pages, w, pi=q.pi(betas[0]), lam=lams[0])
            for meth, (sel, pc) in cur.items():
                us = list(dict.fromkeys(sel))
                S = [idx[u] for u in us if u in idx]
                surr.append(dict(rid=r.rid, delta=r.delta, method=meth, pcov=pc, F=float(Fs.value(Fs.state(S))),
                                 in_pool=len(S) / max(1, len(us)), n=len(us)))
    df = pd.DataFrame(rows)
    os.makedirs(f'{O}/results', exist_ok=True)
    tag = a.tag + ('_idx' if a.index_reqs else '')
    df.to_csv(f'{O}/results/{a.corpus}_{a.variant}_{tag}.csv', index=False)
    if surr:
        pd.DataFrame(surr).to_csv(f'{O}/results/{a.corpus}_{a.variant}_{tag}_surr.csv', index=False)
    if dump:
        pickle.dump(sels, open(f'{O}/results/{a.corpus}_{a.variant}_{tag}_sel.pkl', 'wb'))
    cols = ['pcov', 'segcov', 'complete', 'red']
    s = df.groupby('method')[cols].mean().mul(100).round(1)
    s2 = df[df.delta >= 2].groupby('method')[['pcov', 'complete']].mean().mul(100).round(1).add_suffix('_2')
    pd.set_option('display.width', 200)
    print(pd.concat([s, s2], axis=1).sort_values('pcov', ascending=False).head(60).to_string())
    print(len(reqs), 'requirements', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
