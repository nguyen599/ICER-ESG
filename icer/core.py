"""Selection objectives, greedy algorithms, baselines and page-level set metrics (Sections 3-4)."""
import numpy as np

from .esgcid_common import runs


# ---------------------------------------------------------------- metrics
def set_metrics(sel_pages, ranked_pages, gold, k_used):
    """sel_pages: pages of the selected chunks (with repeats); ranked_pages: page of each chunk in rank
    order (for MRR/nDCG@50 over distinct pages); gold: set of gold pages."""
    sel = set(sel_pages)
    if not gold:  # unanswerable question: no retrieval metrics (the set is still used by the reader)
        nan = float('nan')
        out = dict(pcov=nan, segcov=nan, complete=nan, red=1 - len(sel) / max(1, len(sel_pages)), n_sel=len(sel_pages), k_used=k_used)
        if ranked_pages is not None:
            out.update(mrr=nan, ndcg=nan)
        return out
    R = runs(gold)
    out = dict(pcov=len(sel & gold) / len(gold), segcov=float(np.mean([bool(set(r) & sel) for r in R])),
               complete=float(gold <= sel), red=1 - len(sel) / max(1, len(sel_pages)), n_sel=len(sel_pages), k_used=k_used)
    if ranked_pages is not None:
        pr = list(dict.fromkeys(ranked_pages))[:50]
        rel = [p in gold for p in pr]
        first = next((i for i, r in enumerate(rel) if r), None)
        dcg = sum(1 / np.log2(i + 2) for i, r in enumerate(rel) if r)
        idcg = sum(1 / np.log2(i + 2) for i in range(min(len(gold), 50)))
        out.update(mrr=0.0 if first is None else 1 / (first + 1), ndcg=dcg / idcg)
    return out


# ---------------------------------------------------------------- objective
class Coverage:
    """Page-grouped probabilistic coverage F(S) = sum_a w_a cov_a(S) + lam * sum_{c in S} pi(c).

    R: (m, n) relevance in [0,1]; page: (n,) page index of each candidate; w: (m,); pi: (n,).
    mode: 'page' (Eq. cov), 'chunk' (noisy-or over chunks), 'fl' (facility location: max over S)."""

    def __init__(self, R, page, w, pi=None, lam=0.0, mode='page'):
        self.R = np.clip(np.asarray(R, dtype=np.float64), 0.0, 1.0)
        self.m, self.n = self.R.shape
        self.w = np.asarray(w, dtype=np.float64)
        self.pi = np.zeros(self.n) if pi is None else np.asarray(pi, dtype=np.float64)
        self.lam, self.mode = lam, mode
        _, self.pg = np.unique(np.asarray(page), return_inverse=True)
        self.npg = self.pg.max() + 1 if self.n else 0

    def state(self, S=()):
        st = dict(rho=np.zeros((self.m, self.npg)), best=np.zeros(self.m), q=np.ones(self.m), S=[])
        for c in S:
            self.add(st, c)
        return st

    def cov(self, st):
        if self.mode == 'page':
            return 1 - np.prod(1 - st['rho'], axis=1)
        if self.mode == 'chunk':
            return 1 - st['q']
        return st['best']

    def value(self, st):
        return float(self.w @ self.cov(st) + self.lam * self.pi[st['S']].sum())

    def gains(self, st):
        R = self.R
        if self.mode == 'page':
            rho = st['rho'][:, self.pg]  # (m, n)
            covv = 1 - np.prod(1 - st['rho'], axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                fac = np.where(rho < 1, (1 - covv)[:, None] / (1 - rho), 0.0)
            g = self.w @ (fac * np.clip(R - rho, 0, None))
        elif self.mode == 'chunk':
            g = self.w @ (st['q'][:, None] * R)
        else:
            g = self.w @ np.clip(R - st['best'][:, None], 0, None)
        g = g + self.lam * self.pi
        g[st['S']] = -np.inf
        return g

    def add(self, st, c):
        p = self.pg[c]
        st['rho'][:, p] = np.maximum(st['rho'][:, p], self.R[:, c])
        st['best'] = np.maximum(st['best'], self.R[:, c])
        st['q'] = st['q'] * (1 - self.R[:, c])
        st['S'].append(int(c))


class MixCoverage:
    """Location-aware coverage (1 - eta) sum_a w_a cov_a(S) + eta sum_a w_a cov^G_a(S) + lam sum_{c in S} pi(c), where
    cov^G groups the candidates by a coarser location than the page (a block of b pages or a report section), so that
    a chunk from a location the set has not reached gains more (Section S11). eta = 1 drops the page term. Both terms
    are monotone submodular, so the greedy guarantees of Coverage hold. mode sets the second term's coverage: with
    group = page and mode='fl' (max over the set), eta interpolates between pages taken as independent (eta = 0, the
    noisy-or of Eq. cov) and fully dependent (eta = 1), the sensitivity to the independence assumption."""

    def __init__(self, R, page, group, w, pi=None, lam=0.0, eta=0.5, mode='page'):
        self.Fp, self.Fg = Coverage(R, page, w), Coverage(R, group, w, mode=mode)
        self.m, self.n, self.w = self.Fp.m, self.Fp.n, self.Fp.w
        self.pi = np.zeros(self.n) if pi is None else np.asarray(pi, dtype=np.float64)
        self.lam, self.eta = lam, eta

    def state(self, S=()):
        st = dict(p=self.Fp.state(), g=self.Fg.state(), S=[])
        for c in S:
            self.add(st, c)
        return st

    def cov(self, st):
        return self.Fp.cov(st['p'])

    def value(self, st):
        return float((1 - self.eta) * self.Fp.value(st['p']) + self.eta * self.Fg.value(st['g'])
                     + self.lam * self.pi[st['S']].sum())

    def gains(self, st):
        gp, gg = self.Fp.gains(st['p']), self.Fg.gains(st['g'])
        sel = ~np.isfinite(gp)
        g = (1 - self.eta) * np.where(sel, 0.0, gp) + self.eta * np.where(sel, 0.0, gg) + self.lam * self.pi
        g[sel] = -np.inf
        return g

    def add(self, st, c):
        self.Fp.add(st['p'], c)
        self.Fg.add(st['g'], c)
        st['S'].append(int(c))


def greedy(F, k=None, B=None, length=None, S0=(), rule='gain', info=None):
    """Greedy under |S| <= k, or under sum length <= B. Under B, rule='gain' (the default of the paper, chosen on
    the tuning split) adds the fitting candidate with the largest plain gain, which equals the cardinality greedy
    up to the first candidate it skips because it does not fit, so F(S) >= (1 - 1/e) OPT_j for the j chunks added
    before that skip (info['prefix'] = j); rule='ratio' adds by gain per token, or takes the best single candidate
    if better (1/2 (1 - 1/e) OPT_B); rule='celf' runs both and keeps whichever set has the larger value
    (Leskovec et al., 2007)."""
    if B is not None and rule == 'celf':
        S1, v1 = greedy(F, B=B, length=length, S0=S0, rule='ratio')
        S2, v2 = greedy(F, B=B, length=length, S0=S0, rule='gain')
        return (S1, v1) if v1 >= v2 else (S2, v2)
    st = F.state(S0)
    if B is None:
        while len(st['S']) < min(k, F.n):
            g = F.gains(st)
            c = int(np.argmax(g))
            if not np.isfinite(g[c]):
                break
            F.add(st, c)
        return st['S'], F.value(st)
    length = np.asarray(length, dtype=np.float64)
    used = length[list(S0)].sum() if len(S0) else 0.0
    prefix = None
    while True:
        g = F.gains(st)
        fit = (length + used <= B) & np.isfinite(g)
        if prefix is None and np.isfinite(g).any() and not fit[int(np.argmax(np.where(np.isfinite(g), g, -np.inf)))]:
            prefix = len(st['S'])  # the unconstrained greedy choice does not fit: first skip
        if not fit.any():
            break
        ratio = np.where(fit, g / np.maximum(length, 1.0) if rule == 'ratio' else g, -np.inf)
        c = int(np.argmax(ratio))
        if ratio[c] <= 0:
            break
        F.add(st, c)
        used += length[c]
    S, v = st['S'], F.value(st)
    if info is not None:
        info['prefix'] = len(S) if prefix is None else prefix
    if not S0 and rule == 'ratio':  # best single candidate that fits
        ok = np.where(length <= B)[0]
        if len(ok):
            vals = [F.value(F.state([c])) for c in ok]
            j = int(np.argmax(vals))
            if vals[j] > v:
                return [int(ok[j])], vals[j]
    return S, v


def certificate(F, S, k):
    """Lower bound F(S) / (F(S) + sum of the k largest marginal gains) on F(S)/OPT_k (Eq. cert)."""
    st = F.state(S)
    g = F.gains(st)
    g = np.sort(g[np.isfinite(g)])[::-1][:k]
    v = F.value(st)
    ub = v + np.clip(g, 0, None).sum()
    return v / ub if ub > 0 else 1.0


# ---------------------------------------------------------------- baselines
def topk(scores, k):
    return list(np.argsort(-np.asarray(scores), kind='stable')[:k])


def dedup_rank(order, page, k):
    out, seen = [], set()
    for c in order:
        if page[c] not in seen:
            out.append(c)
            seen.add(page[c])
        if len(out) == k:
            break
    return out


def mmr(rel, emb, k, lam=0.7):
    rel = np.asarray(rel, dtype=np.float64)
    sim = emb @ emb.T
    S, cand = [], list(range(len(rel)))
    while cand and len(S) < k:
        if S:
            red = sim[np.ix_(cand, S)].max(axis=1)
        else:
            red = np.zeros(len(cand))
        sc = lam * rel[cand] - (1 - lam) * red
        j = int(np.argmax(sc))
        S.append(cand.pop(j))
    return S


def xquad(rel_q, R, w, k, lam=0.5):
    """xQuAD: (1-lam) P(c|q) + lam * sum_a w_a P(c|a) prod_{s in S} (1 - P(s|a))."""
    rel_q = np.asarray(rel_q, dtype=np.float64)
    R = np.clip(np.asarray(R, dtype=np.float64), 0, 1)
    nov = np.ones(R.shape[0])
    S = []
    for _ in range(min(k, len(rel_q))):
        sc = (1 - lam) * rel_q + lam * (np.asarray(w) * nov) @ R
        sc[S] = -np.inf
        c = int(np.argmax(sc))
        S.append(c)
        nov = nov * (1 - R[:, c])
    return S


def fill_budget(order, length, B):
    """Take items in rank order while they fit in the token budget (items that do not fit are skipped)."""
    out, used = [], 0.0
    for c in order:
        if used + length[c] <= B:
            out.append(c)
            used += length[c]
    return out


def adagres(sim_q, E, length, B, n_top=20, eps=1e-6, fill=True):
    """AdaGReS (Peng et al., 2025): greedy on alpha*sum sim(q,c) - beta*sum_{pairs} sim(c_i,c_j) under a token
    budget, with beta* = alpha*E[sim(q,x)] / (((kbar-1)/2) * E_{x!=y}[sim(x,y)] + eps) on the top-N pool (Eq. 7)."""
    sim_q = np.asarray(sim_q, dtype=np.float64)
    length = np.asarray(length, dtype=np.float64)
    S_cc = np.clip(E @ E.T, 0, None).astype(np.float64)
    top = np.argsort(-sim_q)[:n_top]
    kbar = max(2.0, B / max(1.0, length[top].mean()))
    sub = S_cc[np.ix_(top, top)]
    pair = (sub.sum() - np.trace(sub)) / max(1, len(top) * (len(top) - 1))
    beta = sim_q[top].mean() / ((kbar - 1) / 2 * pair + eps)
    S, used = [], 0.0
    red = np.zeros(len(sim_q))
    avail = np.ones(len(sim_q), dtype=bool)
    while avail.any():
        g = np.where(avail, sim_q - beta * red, -np.inf)
        c = int(np.argmax(g))
        if g[c] <= 0 and not fill:  # fill=True: keep adding the best marginal gain until the budget is used
            break
        avail[c] = False
        if used + length[c] > B:
            continue
        S.append(c)
        used += length[c]
        red += S_cc[:, c]
    return S, beta


def context_bubble(score, words, bucket, length, B, delta=0.7, rho=0.5):
    """Context Bubble (Khurshid and Sehgal, 2026; Eqs. 10-16): candidates in descending score order; one is added
    only if it fits the token budget B, keeps its section (bucket) within rho * B and shares less than delta of its
    word types with the chunks already selected. Returns the selected indices."""
    S, used, per, seen = [], 0.0, {}, set()
    for c in np.argsort(-np.asarray(score, dtype=np.float64), kind='stable'):
        t = float(length[c])
        if used + t > B or per.get(bucket[c], 0.0) + t > rho * B:
            continue
        wc = words[c]
        if wc and len(wc & seen) / len(wc) >= delta:
            continue
        S.append(int(c))
        used += t
        per[bucket[c]] = per.get(bucket[c], 0.0) + t
        seen |= wc
    return S


def besc(cover, bucket, k=None, B=None, length=None, lam_cov=1.4, lam_red=0.12, w_sec=0.7, w_asp=1.0):
    """BESC-style greedy (Li, 2026, Eqs. 7-8): gain lam_cov * (new aspects covered) / m minus
    lam_red * (w_sec * selected chunks in the same section + w_asp * selected chunks sharing a covered aspect).
    cover: boolean (n candidates, m aspects), candidates in reranker order (ties go to the earlier one).
    Stops at k chunks or, with B and length, when no remaining candidate fits the token budget.
    The file term and the authority bonus are constant within one report and are omitted."""
    cover = np.asarray(cover, dtype=bool)
    n, m = cover.shape
    covered = np.zeros(m, dtype=bool)
    S, used, nsec = [], 0.0, {}
    left = np.ones(n, dtype=bool)
    while left.any() and (k is None or len(S) < k):
        ok = left if B is None else left & (used + np.asarray(length) <= B)
        if not ok.any():
            break
        new = (cover & ~covered).sum(1) / max(m, 1)
        nasp = (cover @ cover[S].T > 0).sum(1) if S else np.zeros(n)
        ns = np.array([nsec.get(b, 0) for b in bucket])
        g = lam_cov * new - lam_red * (w_sec * ns + w_asp * nasp)
        g = np.where(ok, g, -np.inf)
        c = int(np.argmax(g))
        S.append(c)
        left[c] = False
        covered |= cover[c]
        nsec[bucket[c]] = nsec.get(bucket[c], 0) + 1
        if B is not None:
            used += float(length[c])
    return S
