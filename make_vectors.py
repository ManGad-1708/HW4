"""make_vectors.py -- build 16-dimensional stock and investor vectors for HW4.

Usage:  python make_vectors.py [data_dir]   (reads data_dir/*.csv, default ./data, and external.parquet;
                                             writes stocks.csv and managers.csv next to this script)

Runs offline and deterministically (numpy only; WALS uses a fixed seed).

Recipe (details in design.md):
  1. Holdings matrix R (200 investors x stocks) from 13F reports public by the decision date:
     latest quarter = 1, the quarter before = 0.5 (a recently exited position still signals taste).
  2. Weighted ALS (implicit feedback, Hu-Koren-Volinsky) with 15 factors gives investor and stock
     taste vectors for every stock that at least one investor held.
  3. Dimension 16 is a designed "new-listing appetite" axis: investor value = standardised mix of
     log(# recent IPOs held + 0.5) and how far the investor's book extends beyond the 197 large names;
     stock value = 0.3 for listings since July 2025, 0 for established stocks.
  4. Cold-start stocks (2026 listings, and listings no investor held) get their 15 taste factors from a
     ridge regression of warm stocks' factors on SEC industry codes (broad sector, SIC 2/3/4-digit), a
     new-listing flag and filing text: the first 8 whitened principal components of each company's
     bge-base-en-v1.5 embedding (stored in external.parquet by fetch_text.py; prospectus summary filed before
     the listing date for IPOs, Item 1 of the last 10-K/20-F filed before 2025-06-30 for established stocks;
     company name and ticker masked). Their appetite coordinate is 0.3.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DECISION_DATE = "2026-03-02"
K = 16
PARAMS = dict(quarters_back=2, decay=0.5, reg=0.1, conf=5.0, iters=15, seed=0,
              app_beta=0.5, app_prior=0.5, tilt=0.5, sig_ipo=0.3, sig_est=0.0, lam=1.0,
              text_w=1.0, text_dims=8)    # filing-text embeddings (PCA, 8 components) as cold-start features


# ----------------------------------------------------------------------------- data
def load(data_dir=os.path.join(HERE, "data"), ext_path=os.path.join(HERE, "external.parquet")):
    h = pd.read_csv(os.path.join(data_dir, "holdings.csv"))
    c = pd.read_csv(os.path.join(data_dir, "companies.csv"))
    m = pd.read_csv(os.path.join(data_dir, "manager_info.csv"))
    f = pd.read_csv(os.path.join(data_dir, "filings.csv"))
    x = pd.read_parquet(ext_path)
    cols = ["stock_id", "sic"] + (["emb"] if "emb" in x.columns else [])
    c = c.merge(x[cols], on="stock_id", how="left")
    assert c.sic.notna().all(), "every stock needs an SIC code in external.parquet"
    return h, c.set_index("stock_id", drop=False), m, f


def broad_sector(sic):
    """Fixed mapping of SIC ranges to broad sectors (a rule on the code, not on company names)."""
    s = int(sic)
    if 2830 <= s <= 2836 or 3840 <= s <= 3851 or s == 5122 or 8000 <= s <= 8099:
        return "health"
    if 7370 <= s <= 7379:
        return "software"
    if 3570 <= s <= 3579 or 3600 <= s <= 3699 or 3820 <= s <= 3829:
        return "tech_hw"
    if 6000 <= s <= 6799:
        return "finance"
    if 1300 <= s <= 1399 or 2900 <= s <= 2999 or 4900 <= s <= 4999:
        return "energy_util"
    if 1000 <= s <= 1099 or 1400 <= s <= 1499 or 2800 <= s <= 2829 or 2840 <= s <= 2899 or 3300 <= s <= 3399:
        return "materials"
    if 1500 <= s <= 1799 or 3400 <= s <= 3569 or 3580 <= s <= 3599 or 3700 <= s <= 3799 or 4000 <= s <= 4799:
        return "industrial"
    if (2000 <= s <= 2399 or 3000 <= s <= 3099 or 5000 <= s <= 5999 or 7000 <= s <= 7299
            or 7800 <= s <= 7999 or 8200 <= s <= 8299):
        return "consumer"
    return "services"


def text_features(c, dims):
    """PCA of the filing-text embeddings of the stocks in `c` (unsupervised; in the final build all 197 texts,
    in a backtest only the stocks known at its decision date), whitened.
    Companies without text get zeros plus a 'no_text' indicator."""
    have = c["emb"].apply(lambda e: e is not None and not (isinstance(e, float) and np.isnan(e)))
    E = np.vstack([np.asarray(e, float) for e in c.loc[have, "emb"]])
    E = E - E.mean(0)
    U, sv, Vt = np.linalg.svd(E, full_matrices=False)
    Z = U[:, :dims] * np.sqrt(len(E))          # whitened component scores, unit variance
    T = pd.DataFrame(0.0, index=c.index, columns=[f"txt{i}" for i in range(dims)])
    T.loc[have.values] = Z
    T["no_text"] = (~have).astype(float).values
    return T


def stock_features(c, text_w=0.0, text_dims=16):
    F = pd.DataFrame(index=c.index)
    F["const"] = 1.0
    F["ipo"] = (c.status != "established").astype(float)
    keys = {"sector": c.sic.map(broad_sector), "sic2": (c.sic // 100).astype(int).astype(str),
            "sic3": (c.sic // 10).astype(int).astype(str), "sic4": c.sic.astype(int).astype(str)}
    for lv, v in keys.items():
        F = pd.concat([F, pd.get_dummies(v, prefix=lv).astype(float)], axis=1)
    if text_w > 0 and "emb" in c.columns:
        F = pd.concat([F, text_w * text_features(c, text_dims)], axis=1)
    return F


def holdings_matrix(h, D, managers, stocks, quarters_back=2, decay=0.5):
    """1 if held in the latest quarter whose reports are public by D, decay**i for i quarters earlier."""
    hp = h[(h.filing_date <= D) & h.stock_id.isin(stocks)]
    qs = sorted(hp.quarter_end.unique())[-quarters_back:]
    X = pd.DataFrame(0.0, index=managers, columns=stocks)
    for i, q in enumerate(reversed(qs)):
        held = pd.crosstab(hp[hp.quarter_end == q].manager_id, hp[hp.quarter_end == q].stock_id) > 0
        held = held.reindex(index=managers, columns=stocks, fill_value=False).astype(float)
        X = np.maximum(X, (decay ** i) * held)
    return X


# ----------------------------------------------------------------------------- model
def wals(X, k, reg, conf, iters, seed):
    """Implicit-feedback ALS: minimise sum_ij (1 + conf*x_ij)(p_ij - u_i.v_j)^2 + reg(|U|^2 + |V|^2)."""
    rng = np.random.default_rng(seed)
    P = (X > 0).astype(float)
    Cw = 1.0 + conf * X
    n, m = X.shape
    U = rng.normal(0, 0.1, (n, k))
    V = rng.normal(0, 0.1, (m, k))
    I = reg * np.eye(k)
    for _ in range(iters):
        VtV = V.T @ V
        for i in range(n):
            w = Cw[i]
            U[i] = np.linalg.solve(VtV + (V * (w - 1)[:, None]).T @ V + I, (V * w[:, None]).T @ P[i])
        UtU = U.T @ U
        for j in range(m):
            w = Cw[:, j]
            V[j] = np.linalg.solve(UtU + (U * (w - 1)[:, None]).T @ U + I, (U * w[:, None]).T @ P[:, j])
    return U, V


def unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def build(h, c, m, D, stock_ids, p=PARAMS):
    """Vectors for all managers and for `stock_ids`, using only holdings reported publicly by D.
    Stocks without any reported holder in the window are treated as cold-start."""
    managers = m.manager_id.tolist()
    X = holdings_matrix(h, D, managers, list(stock_ids), p["quarters_back"], p["decay"])
    warm = [s for s in stock_ids if X[s].sum() > 0]
    cold = [s for s in stock_ids if s not in warm]
    X = X[warm]

    U, V = wals(X.values, K - 1, p["reg"], p["conf"], p["iters"], p["seed"])
    Mu, Su = unit(U), unit(V)

    # designed appetite axis (investor side)
    is_new = (c.loc[warm, "status"] != "established").values
    n_new = (X.loc[:, is_new] > 0).sum(axis=1).values.astype(float) if is_new.any() else np.zeros(len(X))
    z = np.log(n_new + p["app_prior"])
    z = (z - z.mean()) / (z.std() + 1e-12)
    if p["tilt"]:
        mi = m.set_index("manager_id").loc[managers]
        t = -np.log(mi.positions_in_197_stocks_dec2025.clip(lower=1) / mi.total_positions_dec2025.clip(lower=1)).values
        z = z + p["tilt"] * (t - t.mean()) / t.std()
        z = (z - z.mean()) / z.std()
    M = np.hstack([Mu, p["app_beta"] * z[:, None]])

    # cold start: ridge from industry codes (and filing text) to taste factors; features, including the text PCA,
    # are fitted only on the stocks in this build, i.e. the information available at decision date D
    F = stock_features(c.loc[list(stock_ids)], p.get("text_w", 0.0), p.get("text_dims", 16))
    Fw, Fc = F.loc[warm].values, F.loc[cold].values
    W = np.linalg.solve(Fw.T @ Fw + p["lam"] * np.eye(Fw.shape[1]), Fw.T @ Su)
    Sc = Fc @ W
    sig = lambda ids: np.where(c.loc[ids, "status"].values != "established", p["sig_ipo"], p["sig_est"])
    S = np.vstack([np.hstack([Su, sig(warm)[:, None]]), np.hstack([Sc, sig(cold)[:, None]])])
    # guard: cosine needs non-zero rows
    M[np.abs(M).sum(1) == 0, -1] = 1e-6
    S[np.abs(S).sum(1) == 0, -1] = 1e-6
    S = pd.DataFrame(S, index=warm + cold).loc[list(stock_ids)]
    return pd.DataFrame(M, index=managers), S


def write(df, path, id_col):
    out = df.copy()
    out.columns = [f"d{j}" for j in range(1, K + 1)]
    out.index.name = id_col
    out.round(8).to_csv(path, float_format="%.8f", lineterminator="\n")


def main(data_dir=os.path.join(HERE, "data"), out_dir=HERE):
    """python make_vectors.py [path/to/data] -- default: ./data next to this script."""
    h, c, m, f = load(data_dir=data_dir)
    M, S = build(h, c, m, DECISION_DATE, c.index.tolist())
    write(S, os.path.join(out_dir, "stocks.csv"), "stock_id")
    write(M, os.path.join(out_dir, "managers.csv"), "manager_id")
    print(f"wrote stocks.csv {S.shape} and managers.csv {M.shape}")


if __name__ == "__main__":
    main(*sys.argv[1:])
