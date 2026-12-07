"""backtest.py -- time-respecting checks of the make_vectors.py recipe on 2025 data (not a deliverable).

A  : decision 2025-12-31; Q4-2025 listings are cold; Sep-2025 reports only; outcome = Dec-2025 holdings.
B  : decision 2025-08-31; Q3-2025 listings are cold; no listing history exists yet; outcome = Sep-2025.
CV : decision 2026-03-02; 2025H2 listings hidden in 4 folds (holdings removed), outcome = Dec-2025.
T3 : Jun->Dec and Mar->Sep 2025 new positions in already-trading stocks (Test-3 protocol).
The tilt feature uses Dec-2025 totals from manager_info.csv, so A/B/T3 are run with tilt=0 (strict).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import make_vectors as mv

h, c, m, f = mv.load()
MGR = m.manager_id.tolist()


def cosm(A, B):
    return mv.unit(np.asarray(A, float)) @ mv.unit(np.asarray(B, float)).T


def auc(s, y):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return np.nan
    r = rankdata(np.concatenate([s[y], s[~y]]))
    return (r[: y.sum()].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def held(q, rows, cols):
    sub = h[h.quarter_end == q]
    return (pd.crosstab(sub.manager_id, sub.stock_id) > 0).reindex(index=rows, columns=cols, fill_value=False)


def t12(C, H):
    aucs = {s: auc(C[s].values, H[s].values) for s in C.columns if H[s].sum() >= 3}
    L = list(aucs); pairs = []
    for a in range(len(L)):
        for b in range(a + 1, len(L)):
            A, B = L[a], L[b]
            i = H.index[H[A] & ~H[B]]; j = H.index[H[B] & ~H[A]]
            if len(i) and len(j):
                d = (C.loc[i, A].values[:, None] + C.loc[j, B].values[None, :]
                     - C.loc[i, B].values[:, None] - C.loc[j, A].values[None, :])
                pairs.append(((d > 0) + 0.5 * (d == 0)).mean())
    return np.mean(list(aucs.values())), np.mean(pairs) if pairs else np.nan, len(L), len(pairs)


def sim_t12(p, D, warm_cut, lo, hi, out_q):
    stocks = c.index[(c.status == "established") | ((c.status == "ipo_2025H2") & (c.listing_date <= hi))].tolist()
    cold = c.index[(c.status == "ipo_2025H2") & (c.listing_date > lo) & (c.listing_date <= hi)].tolist()
    M, S = mv.build(h[~h.stock_id.isin(cold)], c, m, D, stocks, p)
    filers = f[f.quarter_end == out_q].manager_id.tolist()
    C = pd.DataFrame(cosm(M.loc[filers], S.loc[cold]), index=filers, columns=cold)
    return t12(C, held(out_q, filers, cold))


def sim_cv(p, nfold=4):
    ipos = c.index[c.status == "ipo_2025H2"].tolist()
    stocks = c.index[c.status != "ipo_2026"].tolist()
    out = []
    for k in range(nfold):
        cold = ipos[k::nfold]
        M, S = mv.build(h[~h.stock_id.isin(cold)], c, m, "2026-03-02", stocks, p)
        filers = f[f.quarter_end == "2025-12-31"].manager_id.tolist()
        C = pd.DataFrame(cosm(M.loc[filers], S.loc[cold]), index=filers, columns=cold)
        out.append(t12(C, held("2025-12-31", filers, cold)))
    n1 = sum(o[2] for o in out); n2 = sum(o[3] for o in out)
    return sum(o[0] * o[2] for o in out) / n1, sum(o[1] * o[3] for o in out if o[3]) / n2, n1, n2


def sim_t3(p, D, base_q, out_q):
    stocks = c.index[(c.status == "established") | ((c.status == "ipo_2025H2") & (c.listing_date <= base_q))].tolist()
    M, S = mv.build(h, c, m, D, stocks, p)
    mg = sorted(set(f[f.quarter_end == out_q].manager_id) & set(f[f.quarter_end == base_q].manager_id))
    C = pd.DataFrame(cosm(M.loc[mg], S.loc[stocks]), index=mg, columns=stocks)
    hb, ha = held(base_q, mg, stocks), held(out_q, mg, stocks)
    new = ha & ~hb
    keep = new.sum(axis=0) >= 3
    pop = held(base_q, MGR, stocks).sum(axis=0)[keep]
    grp = pd.qcut(pop.rank(method="first"), 4, labels=False)
    res = []
    for i in mg:
        g = []
        for q in range(4):
            cols = [s for s in grp.index[grp == q] if not hb.at[i, s]]
            if len(cols) >= 3:
                a = auc(C.loc[i, cols].values, new.loc[i, cols].values)
                if not np.isnan(a):
                    g.append(a)
        if g:
            res.append(np.mean(g))
    return np.mean(res)


def report(p, label):
    strict = dict(p, tilt=0)
    A = sim_t12(strict, "2025-12-31", "2025-09-30", "2025-09-30", "2025-12-31", "2025-12-31")
    B = sim_t12(strict, "2025-08-31", "2025-06-30", "2025-06-30", "2025-09-30", "2025-09-30")
    CV = sim_cv(p)
    T3 = np.mean([sim_t3(strict, "2025-08-31", "2025-06-30", "2025-12-31"),
                  sim_t3(strict, "2025-05-31", "2025-03-31", "2025-09-30")])
    print(f"{label:28s} A: T1 {A[0]:.3f} T2 {A[1]:.3f} (n={A[2]}) | B: T1 {B[0]:.3f} T2 {B[1]:.3f} (n={B[2]}) | "
          f"CV: T1 {CV[0]:.3f} T2 {CV[1]:.3f} (n={CV[2]}) | T3 {T3:.3f}", flush=True)


def tune_text():
    """Compare text weights; prints the table and the setting to put into make_vectors.PARAMS."""
    if "emb" not in c.columns:
        print("external.parquet has no 'emb' column -- add text embeddings (column 'emb') first"); return
    print("text_w text_dims | CV T1  CV T2  | A T1  A T2 | B T2")
    best = None
    for w, d in [(0, 16), (0.5, 16), (1, 16), (2, 16), (1, 8), (1, 32), (2, 32)]:
        p = dict(mv.PARAMS, text_w=w, text_dims=d)
        cv = sim_cv(p)
        A = sim_t12(dict(p, tilt=0), "2025-12-31", "2025-09-30", "2025-09-30", "2025-12-31", "2025-12-31")
        B = sim_t12(dict(p, tilt=0), "2025-08-31", "2025-06-30", "2025-06-30", "2025-09-30", "2025-09-30")
        score = (cv[0] + cv[1]) / 2 + 0.25 * (B[1] - 0.5)     # CV first; B adds 120 more listing pairs
        print(f"{w:6} {d:9} | {cv[0]:.3f}  {cv[1]:.3f} | {A[0]:.3f} {A[1]:.3f} | {B[1]:.3f}", flush=True)
        if best is None or score > best[0] + 0.005:          # require a real gain over no-text
            best = (score, w, d)
    print(f"\nRecommended: PARAMS['text_w'] = {best[1]}, PARAMS['text_dims'] = {best[2]}")


if __name__ == "__main__":
    import sys
    if "--text" in sys.argv:
        tune_text(); raise SystemExit
    P = mv.PARAMS
    report(P, "final recipe")
    report(dict(P, app_beta=1e-9, tilt=0), "no appetite axis")
    report(dict(P, quarters_back=1), "latest quarter only")
    for s in (1, 2):
        report(dict(P, seed=s), f"final, seed {s}")
