"""Verified evaluation of ESG-CID (Section 6.5): the methods scored against judged evidence pages instead of the
content-index labels, over every evaluated test requirement, with prediction-powered inference (PPI).

Every (requirement, page) pair of OUT/verify/{corpus}_pairs.parquet (verify_pool.py) has a label of an LLM judge
(judge_pages.py, evidence = Yes). A stratified random sample of requirements (--sample; strata: split x one gold run or
dispersed) also has reference labels (--ref; the two Claude judges or the expert annotators): every pooled page and a
weighted sample of the other pages. Each metric is a ratio of population totals of per-requirement quantities a(r) and
b(r) (a macro mean is the total of metric x defined over the total of defined). Three estimates are printed:
  judge   the totals with the judge's labels over all requirements;
  sample  the totals with the reference labels over the sample, weighted N_s / n_s (classical estimate);
  PPI     the judge's totals plus the weighted sample mean of (reference - judge): unbiased for the reference totals,
          with the judge's labels lowering the variance (Angelopoulos et al., 2023).
Intervals: bootstrap over reports within each split (--n-boot resamples, seed 0).

Metrics per method m with top-k page set M (E: evidence pages, Q: pooled pages, G: gold pages):
  PCov          |M & G| / |G| (index labels, no judge)
  PCov-conf     |M & G & E| / |G & E|
  EvRec         |M & E & Q| / |E & Q|          (pooled recall)
  EvRec-all     total |M & E| / total |E|      (pages of the whole report; needs the exhaustive labels)
  EvPrec        |M & E| / |M|
  EvHit         M contains an evidence page (requirements with an evidence page in the pool)
  RegCov        share of the evidence regions (runs of consecutive pooled evidence pages) that M reaches
Also printed: the judge's agreement with the reference labels, the ranking agreement (Kendall tau) between PCov and
the verified metrics, the confirmation rate of the gold pages that only one of two methods selects, and the share of
the reports' evidence that the pool holds.

Usage: python -I scripts/verification/verified_eval.py OUT --judge gemma4 --ref ref_labels.csv --sample sample.csv
       [--methods icer,icer_ft,...] [--pairs icer:hybrid_dedup,...] [--n-boot 2000] [--csv summary.csv]
ref_labels.csv: rid, page, y (1 evidence, 0 not) and w (1 for pooled pages; the inverse inclusion probability for
sampled unpooled pages). sample.csv: rid of the sampled requirements. Only aggregates are printed.
"""
import argparse
import glob

import numpy as np
import pandas as pd

SPLITS = ['test_gri', 'test_esrs']
NAMES = {'icer': 'ICER', 'icer_ft': 'ICER-FT', 'icer_d': 'ICER-D', 'hybrid_dedup': 'Hybrid+dedup',
         'cal_dedup': 'Calibrated Hybrid+CE+dedup', 'ircot_dedup': 'IRCoT-style+dedup', 'gteft_dedup': 'gte-FT+dedup',
         'bm25_dedup': 'BM25+dedup', 'dense_dedup': 'Dense+dedup'}
METRICS = ['PCov', 'PCov-conf', 'EvRec', 'EvRec-all', 'EvPrec', 'EvHit', 'RegCov']


def runs(pages):
    out = []
    for p in sorted(pages):
        if out and p == out[-1][-1] + 1:
            out[-1].append(p)
        else:
            out.append([p])
    return out


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return (po - pe) / (1 - pe)


def kendall(x, y):
    n, s = len(x), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return s / (n * (n - 1) / 2)


def quantities(g, ev, w, methods):
    """Per-requirement (a, b) of every metric and method from one requirement's pairs g, evidence labels ev (0/1,
    NaN = unlabelled) and weights w of the unpooled pages."""
    pooled = g.prio.to_numpy() == 0
    page = g.page.to_numpy()
    gold = g.gold.to_numpy()
    lab = ~np.isnan(ev)
    e = np.where(lab, ev, 0.0)
    eq = e * pooled
    out = {}
    nE = eq.sum()
    # evidence in the whole report: pooled evidence + weighted evidence of the labelled unpooled pages
    nE_all = nE + (e * w * (~pooled & lab)).sum()
    regions = runs(page[eq > 0])
    for m in methods:
        M = g[f'in_{m}'].to_numpy()
        ng, ngc = gold.sum(), (gold * eq).sum()
        out[('PCov', m)] = (M[gold].mean() if ng else 0.0, float(ng > 0))
        out[('PCov-conf', m)] = ((M * gold * eq).sum() / ngc if ngc else 0.0, float(ngc > 0))
        out[('EvRec', m)] = ((M * eq).sum() / nE if nE else 0.0, float(nE > 0))
        out[('EvRec-all', m)] = ((M * eq).sum(), nE_all)
        out[('EvPrec', m)] = ((M * eq).sum() / M.sum() if M.sum() else 0.0, float(M.sum() > 0))
        out[('EvHit', m)] = (float((M * eq).sum() > 0) if nE else 0.0, float(nE > 0))
        sel = set(page[M])
        out[('RegCov', m)] = (np.mean([bool(set(r) & sel) for r in regions]) if regions else 0.0, float(bool(regions)))
    out[('pool_share', '')] = (nE, nE_all)
    out[('gold_conf', '')] = ((gold * eq).sum(), gold.sum())
    return out


def gain_quantities(g, ev, pairs):
    """Gold pages selected by only one method of a pair: (confirmed, count) for each side."""
    gold = g.gold.to_numpy()
    e = np.nan_to_num(ev) * (g.prio.to_numpy() == 0)
    out = {}
    for t, b in pairs:
        T, B = g[f'in_{t}'].to_numpy(), g[f'in_{b}'].to_numpy()
        for side, msk in [(t, gold & T & ~B), (b, gold & B & ~T)]:
            out[(f'only:{t}|{b}', side)] = ((e * msk).sum(), msk.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--judge', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--sample', required=True)
    ap.add_argument('--methods', default='')
    ap.add_argument('--pairs', default='icer:hybrid_dedup,icer:cal_dedup,icer:ircot_dedup,icer:gteft_dedup,'
                    'icer_ft:gteft_dedup,icer_ft:ircot_dedup')
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--csv', default='')
    a = ap.parse_args()
    P = pd.concat([pd.read_parquet(f'{a.out}/verify/{c}_pairs.parquet').assign(corpus=c) for c in SPLITS], ignore_index=True)
    methods = a.methods.split(',') if a.methods else [c[3:] for c in P.columns if c.startswith('in_')]
    pairs = [tuple(x.split(':')) for x in a.pairs.split(',') if all(m in methods for m in x.split(':'))]
    J = pd.concat([pd.read_json(f, lines=True) for f in glob.glob(f'{a.out}/verify/test_*_{a.judge}.*.jsonl')], ignore_index=True)
    J = J.dropna(subset=['label']).drop_duplicates(['rid', 'page'], keep='last')
    P = P.merge(J[['rid', 'page', 'label']], on=['rid', 'page'], how='left')
    R = pd.read_csv(a.ref)
    P = P.merge(R[['rid', 'page', 'y', 'w']], on=['rid', 'page'], how='left')
    sample = set(pd.read_csv(a.sample).rid)
    P['sample'] = P.rid.isin(sample)
    unpooled_ref = bool((R.w != 1).any())
    metrics = METRICS if unpooled_ref else [m for m in METRICS if m != 'EvRec-all']
    if not unpooled_ref:
        print('no weighted sample of unpooled pages in the reference: EvRec-all and the pool share are not estimated')
    elif P[P.prio > 0].label.isna().any():
        unpooled_ref = False
        metrics = [m for m in METRICS if m != 'EvRec-all']
        print(f'{int(P[P.prio > 0].label.isna().sum())} unpooled pairs have no judge label: EvRec-all and the pool share '
              'need the judge on every page and are not estimated')
    pq = P[P.prio == 0]
    print(f'{P.rid.nunique()} requirements, {len(P)} pairs ({len(pq)} pooled); judge labels for '
          f'{100 * pq.label.notna().mean():.1f}% of the pooled and {100 * P[P.prio > 0].label.notna().mean():.1f}% of '
          f'the other pairs; {len(sample & set(P.rid))} sampled requirements, reference labels for '
          f'{100 * pq[pq["sample"]].y.notna().mean():.1f}% of their pooled pairs')
    # ------------------------------------------------------------------ judge vs reference
    s = P[P['sample'] & P.y.notna() & P.label.notna()]
    for name, d in [('pooled', s[s.prio == 0]), ('unpooled (sampled)', s[s.prio > 0])]:
        if len(d):
            jy, ry = (d.label == 'Yes').to_numpy(), d.y.to_numpy() == 1
            print(f'judge vs reference on {len(d)} {name} pages: kappa (evidence vs rest) {kappa(jy, ry):.2f}; '
                  f'reference evidence {100 * ry.mean():.1f}%, judge {100 * jy.mean():.1f}%; sensitivity '
                  f'{100 * jy[ry].mean():.1f}%, specificity {100 * (~jy[~ry]).mean():.1f}%')
    # ------------------------------------------------------------------ per-requirement quantities
    strata = P.drop_duplicates('rid')[['rid', 'corpus', 'report']].set_index('rid')
    reqs = pd.read_parquet(f'{a.out}/reqs.parquet').set_index('rid')
    strata['disp'] = np.where(reqs.loc[strata.index, 'delta'] >= 2, 'dispersed', 'single')
    strata['stratum'] = strata.corpus + '/' + strata.disp
    Ns = strata.stratum.value_counts()
    ns = strata[strata.index.isin(sample)].stratum.value_counts()
    strata['v'] = [Ns[x] / ns[x] if r in sample else 0.0 for r, x in zip(strata.index, strata.stratum)]
    rows = []
    for rid, g in P.groupby('rid', sort=False):
        evj = np.where(g.label.isna(), np.nan, (g.label == 'Yes').astype(float))
        q = {('g',) + k: v for k, v in quantities(g, evj, np.ones(len(g)), methods).items()}
        q.update({('g',) + k: v for k, v in gain_quantities(g, evj, pairs).items()})
        if rid in sample:
            evr = g.y.to_numpy(dtype=float)
            wr = np.nan_to_num(g.w.to_numpy(dtype=float), nan=0.0)
            q.update({('h',) + k: v for k, v in quantities(g, evr, wr, methods).items()})
            q.update({('h',) + k: v for k, v in gain_quantities(g, evr, pairs).items()})
        rows.append((rid, q))
    keys = sorted({k[1:] for _, q in rows for k in q})
    idx = [r for r, _ in rows]
    st = strata.loc[idx]
    A = {s_: {k: np.array([q.get((s_,) + k, (0.0, 0.0))[0] for _, q in rows]) for k in keys} for s_ in 'gh'}
    B = {s_: {k: np.array([q.get((s_,) + k, (0.0, 0.0))[1] for _, q in rows]) for k in keys} for s_ in 'gh'}
    v = st.v.to_numpy()
    rep = (st.corpus + '/' + st.report).to_numpy()
    reps = {c: sorted(set(rep[st.corpus.to_numpy() == c])) for c in SPLITS}
    rng = np.random.default_rng(0)
    boot = {c: [rng.integers(0, len(reps[c]), len(reps[c])) for _ in range(a.n_boot)] for c in SPLITS}

    def est(k, mask, kind, k2=None):
        """Point estimate and bootstrap interval of a ratio (difference of two ratios when k2 is given)."""
        def parts(kk):
            ag, bg, ah, bh = A['g'][kk], B['g'][kk], A['h'][kk], B['h'][kk]
            if kind == 'judge':
                return ag, bg
            if kind == 'sample':
                return v * ah, v * bh
            return ag + v * (ah - ag), bg + v * (bh - bg)
        na, nb = parts(k)
        if k2 is not None:
            na2, _ = parts(k2)
            na = na - na2
        cs = [c for c in SPLITS if mask[st.corpus.to_numpy() == c].any()]
        per = {c: pd.DataFrame({'a': na, 'b': nb, 'r': rep})[mask & (st.corpus.to_numpy() == c)].groupby('r')[['a', 'b']].sum()
               .reindex(reps[c]).fillna(0.0).to_numpy() for c in cs}
        tot = sum(x.sum(axis=0) for x in per.values())
        pt = tot[0] / tot[1] if tot[1] else np.nan
        bs = []
        for i in range(a.n_boot):
            t = sum(per[c][boot[c][i]].sum(axis=0) for c in cs)
            bs.append(t[0] / t[1] if t[1] else np.nan)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return 100 * pt, 100 * lo, 100 * hi

    summary = []
    for split in SPLITS + ['both']:
        mask = np.ones(len(st), bool) if split == 'both' else (st.corpus.to_numpy() == split)
        print(f'\n== {split}: {int(mask.sum())} requirements ({int((mask & (v > 0)).sum())} sampled)')
        pt = est(('pool_share', ''), mask, 'PPI') if unpooled_ref else None
        gc = {kind: est(('gold_conf', ''), mask, kind) for kind in ['judge', 'sample', 'PPI']}
        print('  gold pages confirmed as evidence: ' + '; '.join(f'{k} {x[0]:.1f} [{x[1]:.1f}, {x[2]:.1f}]' for k, x in gc.items()))
        if pt:
            print(f'  share of the evidence pages of the reports that the pool holds (PPI): {pt[0]:.1f} [{pt[1]:.1f}, {pt[2]:.1f}]')
        tab = {}
        for kind in ['judge', 'sample', 'PPI']:
            for met in metrics:
                for m in methods:
                    tab[(kind, met, m)] = est((met, m), mask, kind)
                    summary.append(dict(split=split, estimate=kind, metric=met, method=NAMES.get(m, m),
                                        value=round(tab[(kind, met, m)][0], 2), lo=round(tab[(kind, met, m)][1], 2),
                                        hi=round(tab[(kind, met, m)][2], 2)))
        for kind in ['judge', 'sample', 'PPI']:
            T = pd.DataFrame({met: [tab[(kind, met, m)][0] for m in methods] for met in metrics},
                             index=[NAMES.get(m, m) for m in methods])
            print(f'  -- {kind}')
            print('\n'.join('     ' + x for x in T.round(1).to_string().split('\n')))
        pc = [tab[('PPI', 'PCov', m)][0] for m in methods]
        print('  Kendall tau of the method ranking by PCov against: ' + ', '.join(
            f'{met} {kendall(pc, [tab[("PPI", met, m)][0] for m in methods]):.2f}' for met in metrics[1:]))
        for t, b in pairs:
            parts = []
            for met in [x for x in ['PCov', 'PCov-conf', 'EvRec', 'EvRec-all', 'EvPrec', 'RegCov'] if x in metrics]:
                d = est((met, t), mask, 'PPI', k2=(met, b))
                parts.append(f'{met} {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]')
                summary.append(dict(split=split, estimate='PPI', metric=met, method=f'{NAMES.get(t, t)} - {NAMES.get(b, b)}',
                                    value=round(d[0], 2), lo=round(d[1], 2), hi=round(d[2], 2)))
            print(f'  {NAMES.get(t, t)} - {NAMES.get(b, b)} (PPI): ' + '; '.join(parts))
            k = f'only:{t}|{b}'
            nt, nb_ = int(B['g'][(k, t)][mask].sum()), int(B['g'][(k, b)][mask].sum())
            nts, nbs = int(B['h'][(k, t)][mask].sum()), int(B['h'][(k, b)][mask].sum())
            line = f'     gold pages selected only by {NAMES.get(t, t)} ({nt}; {nts} sampled) / only by {NAMES.get(b, b)} ({nb_}; {nbs}), confirmed:'
            for kind in ['judge', 'sample', 'PPI']:
                ct, cb = est((k, t), mask, kind), est((k, b), mask, kind)
                line += f' {kind} {ct[0]:.1f} [{ct[1]:.1f}, {ct[2]:.1f}] / {cb[0]:.1f} [{cb[1]:.1f}, {cb[2]:.1f}];'
            print(line)
    if a.csv:
        pd.DataFrame(summary).to_csv(a.csv, index=False)
        print('->', a.csv)


if __name__ == '__main__':
    main()
