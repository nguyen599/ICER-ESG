"""Smoke test on synthetic data: no ESG-CID files, no GPU, no models; runs in a few seconds on a CPU.

Usage (from the repository root): python -I tests/smoke_synthetic.py [--write]

Builds seeded synthetic requirements (aspects with weights, candidate chunks on pages, relevance, structure prior,
chunk lengths in tokens) and checks
  1. the page-grouped objective F is monotone and submodular on random nested sets (Proposition 1), and so are
     its location-aware and page-dependence variants (MixCoverage);
  2. greedy under a cardinality budget reaches (1 - 1/e) OPT_k (exhaustive search on small instances);
  3. under a token budget, greedy by plain gain (the default) reaches (1 - 1/e) OPT_j for the j chunks added
     before its first skip, and greedy by gain per token with the best-singleton check 1/2 (1 - 1/e) OPT_B;
  4. restart-or-continue after re-retrieval never lowers the objective (Proposition 2);
  5. the certificate F(S) / (F(S) + sum of the k largest gains) is a lower bound on F(S) / OPT_k;
  6. PCov, SegCov, Complete and Red on a hand-checked example;
and compares the selected sets and objective values on larger instances with tests/expected_smoke.json
(--write regenerates that file). The exit status is 0 when every check passes.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # repository root
from icer.core import Coverage, MixCoverage, certificate, greedy, set_metrics  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E = 1 - 1 / np.e
TOL = 1e-9
FAILED = []


def check(ok, what):
    print(('ok    ' if ok else 'FAIL  ') + what)
    if not ok:
        FAILED.append(what)


def instance(seed, m=4, n=40, pages=15, lam=0.1):
    """Synthetic requirement: relevance skewed towards 0 (few strong matches), as in the candidate pools.
    Only rng.random() is used, so the data do not depend on the sampling algorithms of a numpy version."""
    rng = np.random.default_rng(seed)
    R = rng.random((m, n)) ** 3
    page = np.floor(rng.random(n) * pages).astype(int)
    w = rng.random(m) + 0.2
    w = w / w.sum()
    pi = rng.random(n)
    length = np.floor(40 + rng.random(n) * 660)
    return Coverage(R, page, w, pi=pi * 0.3, lam=lam), length


def value(F, S):
    return F.value(F.state(list(S)))


def opt_k(F, k):
    return max(value(F, S) for S in itertools.combinations(range(F.n), k))


def opt_budget(F, length, B):
    best = 0.0
    for r in range(1, F.n + 1):
        for S in itertools.combinations(range(F.n), r):
            if length[list(S)].sum() <= B:
                best = max(best, value(F, S))
    return best


def properties():
    # 1. monotone submodular
    rng = np.random.default_rng(7)
    worst_mono, worst_sub = np.inf, np.inf
    for t in range(300):
        F, _ = instance(100 + t % 5)
        perm = rng.permutation(F.n)
        a, b = sorted(np.floor(rng.random(2) * 20).astype(int))
        A, Bset, c = list(perm[:a]), list(perm[:b + 1]), int(perm[25])
        gA, gB = F.gains(F.state(A))[c], F.gains(F.state(Bset))[c]
        worst_mono = min(worst_mono, gB)
        worst_sub = min(worst_sub, gA - gB)
    check(worst_mono >= -TOL, f'monotone: smallest marginal gain {worst_mono:.3g} >= 0 (300 random sets)')
    check(worst_sub >= -TOL, f'submodular: smallest gain(c|A) - gain(c|B) for A in B is {worst_sub:.3g} >= 0')
    worst_mono, worst_sub = np.inf, np.inf
    for t in range(300):  # page blocks (mode 'page') or pages taken as dependent (mode 'fl'), eta 0.25 to 1
        F, _ = instance(100 + t % 5)
        fl = t % 2 == 0
        M = MixCoverage(F.R, F.pg, F.pg if fl else F.pg // 3, F.w, pi=F.pi, lam=F.lam, eta=(0.25, 0.5, 1.0)[t % 3],
                        mode='fl' if fl else 'page')
        perm = rng.permutation(F.n)
        a, b = sorted(np.floor(rng.random(2) * 20).astype(int))
        A, Bset, c = list(perm[:a]), list(perm[:b + 1]), int(perm[25])
        gA, gB = M.gains(M.state(A))[c], M.gains(M.state(Bset))[c]
        worst_mono = min(worst_mono, gB)
        worst_sub = min(worst_sub, gA - gB)
    check(worst_mono >= -TOL and worst_sub >= -TOL,
          f'variants (page blocks, dependent pages): smallest gain {worst_mono:.3g}, smallest gain difference {worst_sub:.3g} >= 0')

    # 2. cardinality greedy, 3. token budget, 5. certificate: exhaustive search on small instances
    r_card, r_gain, r_ratio, r_cert = [], [], [], []
    for seed in range(5):
        F, length = instance(seed, m=3, n=12, pages=6)
        k = 4
        S, v = greedy(F, k=k)
        o = opt_k(F, k)
        r_card.append(v / o)
        r_cert.append(o and certificate(F, S, k) - v / o)
        B = 900.0
        info = {}
        Sg, vg = greedy(F, B=B, length=length, rule='gain', info=info)
        j = info['prefix']
        r_gain.append(vg / opt_k(F, j) if j else 1.0)
        Sr, vr = greedy(F, B=B, length=length, rule='ratio')
        r_ratio.append(vr / opt_budget(F, length, B))
        check(length[Sg].sum() <= B and length[Sr].sum() <= B, f'seed {seed}: both token-budget sets fit B={B:.0f}')
    check(min(r_card) >= E - TOL, f'cardinality greedy: worst F(S)/OPT_k = {min(r_card):.3f} >= 1 - 1/e = {E:.3f}')
    check(min(r_gain) >= E - TOL, f'gain rule: worst F(S)/OPT_j = {min(r_gain):.3f} >= 1 - 1/e')
    check(min(r_ratio) >= E / 2 - TOL, f'ratio rule: worst F(S)/OPT_B = {min(r_ratio):.3f} >= (1 - 1/e)/2 = {E / 2:.3f}')
    check(max(r_cert) <= TOL, f'certificate <= F(S)/OPT_k (largest excess {max(r_cert):.3g})')

    # 4. restart-or-continue after re-retrieval: new candidates and relevance raised to the maximum
    worst = np.inf
    for seed in range(10):
        F1, length1 = instance(200 + seed, n=30)
        Fx, lengthx = instance(300 + seed, n=40)
        R2 = np.maximum(np.hstack([F1.R, np.zeros((F1.m, 10))]), Fx.R * 0.9)
        page2 = np.concatenate([F1.pg, 100 + np.arange(10) % 4])
        pi2 = np.concatenate([F1.pi, Fx.pi[30:]])
        F2 = Coverage(R2, page2, F1.w, pi=pi2, lam=F1.lam)
        length2 = np.concatenate([length1, lengthx[30:]])
        S1, v1 = greedy(F1, B=2048, length=length1, rule='gain')
        Sn, vn = greedy(F2, B=2048, length=length2, rule='gain')
        Sc, vc = greedy(F2, B=2048, length=length2, S0=S1, rule='gain')
        worst = min(worst, max(vn, vc) - v1)
    check(worst >= -TOL, f'restart-or-continue never lowers F (smallest change {worst:.4f} over 10 instances)')

    # 6. set metrics: gold pages {1, 2, 3, 9} form the runs [1, 2, 3] and [9]
    m = set_metrics([1, 1, 2, 5, 9], None, {1, 2, 3, 9}, 5)
    want = dict(pcov=0.75, segcov=1.0, complete=0.0, red=0.2)
    check(all(abs(m[x] - y) < TOL for x, y in want.items()), f'set metrics {({x: m[x] for x in want})} == {want}')


def outputs():
    out = {}
    for seed in (0, 1, 2):
        F, length = instance(seed)
        S, v = greedy(F, k=10)
        info = {}
        Sg, vg = greedy(F, B=2048, length=length, rule='gain', info=info)
        Sr, vr = greedy(F, B=2048, length=length, rule='ratio')
        out[f'seed{seed}'] = dict(k10=dict(S=[int(c) for c in S], F=round(v, 10), cert=round(certificate(F, S, 10), 10)),
                                  B2048_gain=dict(S=[int(c) for c in Sg], F=round(vg, 10), prefix=int(info['prefix']),
                                                  tokens=float(length[Sg].sum())),
                                  B2048_ratio=dict(S=[int(c) for c in Sr], F=round(vr, 10), tokens=float(length[Sr].sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true', help='regenerate tests/expected_smoke.json')
    a = ap.parse_args()
    properties()
    got = outputs()
    path = os.path.join(HERE, 'expected_smoke.json')
    if a.write:
        json.dump(got, open(path, 'w'), indent=1)
        print('wrote', path)
    want = json.load(open(path))
    for name, case in want.items():
        for run, exp in case.items():
            g = got[name][run]
            same = g['S'] == exp['S'] and all(abs(g[x] - exp[x]) < 1e-8 for x in exp if x != 'S')
            check(same, f'{name} {run}: {len(g["S"])} chunks, F = {g["F"]:.6f} as expected')
    print('all checks passed' if not FAILED else f'{len(FAILED)} checks failed')
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
