"""Per-expiry forward recovery and the honest treatment of the implied rate.

The empirical finding this module is built around
-------------------------------------------------
Put-call parity says C - P = D*(F - K). Regressing (C-P) on K over all strikes
recovers the forward well but produces absurd rates: on 2026-08-17 the
per-expiry implied rates came out at -314%, +17%, -195%, +53%. That is not
noise, it is non-identification. Writing the regression variance out,

    Var(D_hat) = sigma_eps^2 / sum_j (K_j - Kbar)^2 ,   r = -ln(D)/T
    =>  se(r_hat) ~ se(D_hat) / T

With ~60 NIFTY strikes, sd(K) ~ 1400 points and settlement residuals reaching
several hundred points in the stale wings, se(D_hat) ~ 1.8e-3, giving
se(r_hat) ~ 8.3% at T=0.022 and ~1.5% at T=0.118. The observed spread is exactly
what that predicts. The rate is not recoverable per expiry from EOD settlement
marks, and no amount of robust regression changes that -- the information is not
in the data.

What this module does about it
------------------------------
1. Estimates the FORWARD, which is well determined, by a route that does not
   lean on the rate: a vega-weighted root-find on the call-minus-put implied
   volatility gap over a near-ATM band.
2. Reports the per-expiry rate WITH its confidence interval and an explicit
   `r_identified` flag, which is expected to be False almost everywhere. The
   non-identification is a result, and it is published rather than hidden.
3. Estimates one panel-pooled rate across all dates, where there is enough
   cross-sectional information for the estimate to mean something.
4. Demonstrates the choice barely matters, by refitting across r in [4%, 8%] and
   reporting the induced change in implied vol and forward (see
   rate_sensitivity). This converts an unidentifiable nuisance parameter into a
   measured non-issue.

Where an index future exists (the three monthly expiries) its settlement price
is an independent check on the parity forward -- ground truth that was not used
in the estimation. Weekly expiries have no future, so parity is genuinely
required there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import theilslopes

from . import bsm
from . import config as cfg


# --------------------------------------------------------------------------
# Pairing and per-strike synthetic forwards
# --------------------------------------------------------------------------


def pair_slice(g: pd.DataFrame) -> pd.DataFrame:
    """Inner-join the call and put legs of one slice on strike.

    Only strikes where BOTH legs survived the liquidity filter can carry parity
    information, so the pairing is deliberately strict.
    """
    keep = g[g["liq_pass"]]
    piv = keep.pivot_table(index="strike", columns="cp", values="settle", aggfunc="first")
    if not {"CE", "PE"} <= set(piv.columns):
        return pd.DataFrame(columns=["strike", "C", "P", "oi", "volume"])
    oi = keep.pivot_table(index="strike", columns="cp", values="oi", aggfunc="first")
    vol = keep.pivot_table(index="strike", columns="cp", values="volume", aggfunc="first")
    out = pd.DataFrame({
        "strike": piv.index.astype(float),
        "C": piv["CE"].values,
        "P": piv["PE"].values,
    }).dropna()
    out["oi"] = oi.reindex(out["strike"]).min(axis=1).values
    out["volume"] = vol.reindex(out["strike"]).min(axis=1).values
    return out.reset_index(drop=True)


def per_strike_forwards(pairs: pd.DataFrame, D: float) -> pd.DataFrame:
    """F_j = K_j + (C_j - P_j)/D, one synthetic forward per paired strike.

    The dispersion of these is the honest measure of parity quality on this data
    -- far more informative than a regression R^2, which is dominated by the
    trivial K term.
    """
    out = pairs.copy()
    out["F_j"] = out["strike"] + (out["C"] - out["P"]) / D
    return out


def _iqr_bps(x: np.ndarray, centre: float) -> float:
    if len(x) < 4 or not np.isfinite(centre) or centre <= 0:
        return float("nan")
    q1, q3 = np.percentile(x, [25, 75])
    return 1e4 * (q3 - q1) / centre


# --------------------------------------------------------------------------
# The forward estimator
# --------------------------------------------------------------------------


def _atm_band(strikes: np.ndarray, F0: float, T: float, sigma_atm: float) -> np.ndarray:
    """Boolean mask selecting the near-ATM strikes used for the root-find."""
    k = np.log(strikes / F0)
    width = min(cfg.ATM_BAND_K, cfg.ATM_BAND_SD * sigma_atm * np.sqrt(max(T, 1e-12)))
    mask = np.abs(k) <= width
    # Floor: always keep the N strikes nearest the money, so a very tight band on
    # a short-dated slice cannot starve the estimator.
    if mask.sum() < cfg.ATM_BAND_MIN_STRIKES:
        nearest = np.argsort(np.abs(k))[: min(cfg.ATM_BAND_MIN_STRIKES, len(k))]
        mask = np.zeros_like(mask)
        mask[nearest] = True
    return mask


def _iv_gap(F: float, K: np.ndarray, C: np.ndarray, P: np.ndarray, T: float, D: float):
    """(sigma_call - sigma_put) at each strike, for a trial forward F."""
    ivc, sc = bsm.implied_vol(C, F, K, T, D, "CE")
    ivp, sp = bsm.implied_vol(P, F, K, T, D, "PE")
    ok = (sc <= 1) & (sp <= 1) & np.isfinite(ivc) & np.isfinite(ivp)
    return ivc, ivp, ok


def solve_forward(pairs: pd.DataFrame, T: float, D: float, F_seed: float) -> dict:
    """Find F by zeroing the vega-weighted call-minus-put implied-vol gap.

    Why this and not price-space OLS on (C-P) vs K:

    * sigma_C - sigma_P is strictly decreasing in F at every strike (raising F
      raises the model call and lowers the model put at fixed sigma, so to match
      fixed observed prices sigma_C must fall and sigma_P must rise). The
      weighted sum is therefore strictly monotone and has a unique root.
    * The objective IS the acceptance metric. The gate on this slice is the ATM
      call/put implied-vol gap, so the estimator optimises exactly the quantity
      the gate measures, rather than a proxy in a different space.
    * Price-space OLS weights a stale deep-wing mark equally with an ATM one;
      the unweighted vol gap over-weights the wings (weight ~ 1/vega). Vega
      weighting on a near-ATM band is the correct middle.

    Weights are frozen at the seed forward so that the weighting cannot itself
    perturb the monotonicity of the objective.
    """
    K = pairs["strike"].to_numpy(float)
    C = pairs["C"].to_numpy(float)
    P = pairs["P"].to_numpy(float)

    # Seed IVs and an ATM vol, used to size the band and set the weights.
    ivc0, ivp0, ok0 = _iv_gap(F_seed, K, C, P, T, D)
    if ok0.sum() < 3:
        return {"F": np.nan, "n_band": 0, "reason": "too few invertible paired strikes"}
    atm_guess = float(np.nanmedian(np.where(ok0, 0.5 * (ivc0 + ivp0), np.nan)))
    if not np.isfinite(atm_guess) or atm_guess <= 0:
        atm_guess = 0.15

    band = _atm_band(K, F_seed, T, atm_guess) & ok0
    if band.sum() < cfg.MIN_PAIRED_BAND:
        # Fall back to the nearest strikes rather than abandoning the slice; the
        # n_band column records the shortfall so it is visible downstream.
        order = np.argsort(np.abs(np.log(K / F_seed)))
        band = np.zeros(len(K), bool)
        band[order[: min(cfg.ATM_BAND_MIN_STRIKES, len(K))]] = True
        band &= ok0

    Kb, Cb, Pb = K[band], C[band], P[band]
    sig0 = 0.5 * (ivc0[band] + ivp0[band])
    w = bsm.vega(F_seed, Kb, T, sig0, D)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        return {"F": np.nan, "n_band": int(band.sum()), "reason": "zero total vega in band"}
    w = w / w.sum()

    # Strikes that cannot be inverted at a trial F (a put quoted below its
    # intrinsic value D*(K-F), say) are dropped from the average rather than
    # vetoing the evaluation. Requiring every strike to be invertible is too
    # brittle on settlement data: the marks are internally inconsistent by
    # around a basis point -- they are rounded to a 0.05 tick and struck at
    # different times -- so a single stale deep-ITM quote can otherwise exclude
    # the true forward from the search interval entirely.
    def obj(F: float) -> float:
        ivc, ivp, ok = _iv_gap(F, Kb, Cb, Pb, T, D)
        ww = np.where(ok, w, 0.0)
        s = ww.sum()
        if s <= 0:
            # Must be NaN, never 0.0: zero is exactly the root being searched
            # for, so an endpoint at which nothing inverts would otherwise be
            # reported as a perfect fit. That failure returned F = 0.97*F_seed
            # to the basis point on the near-dated NIFTY slices -- self
            # consistent, tightly dispersed, and 300bp wrong.
            return np.nan
        return float((ww * np.where(ok, ivc - ivp, 0.0)).sum() / s)

    # Widen from a tight interval around the seed until the root is bracketed,
    # stopping before the objective stops being computable. The seed is the
    # median per-strike synthetic forward and is already accurate to a few bps,
    # so the first candidate normally succeeds.
    bracket = None
    for frac in (0.001, 0.002, 0.005, 0.01, 0.02, cfg.F_BRACKET):
        lo, hi = F_seed * (1 - frac), F_seed * (1 + frac)
        f_lo, f_hi = obj(lo), obj(hi)
        if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
            break
        if f_lo * f_hi <= 0:
            bracket = (lo, hi)
            break
    if bracket is None:
        return {"F": np.nan, "n_band": int(band.sum()),
                "reason": "no sign change in any computable bracket around the seed"}

    F = brentq(obj, *bracket, xtol=1e-8 * F_seed, maxiter=200)

    # Post-fit diagnostics at the solution.
    ivc, ivp, ok = _iv_gap(F, Kb, Cb, Pb, T, D)
    j = int(np.argmin(np.abs(np.log(Kb / F))))
    resid = np.abs(Cb - Pb - D * (F - Kb))
    return {
        "F": float(F),
        "n_band": int(band.sum()),
        "atm_strike": float(Kb[j]),
        "atm_iv_ce": float(ivc[j]) if ok[j] else np.nan,
        "atm_iv_pe": float(ivp[j]) if ok[j] else np.nan,
        "atm_iv_gap_volpts": float(abs(ivc[j] - ivp[j]) * 100) if ok[j] else np.nan,
        "band_iv_gap_volpts": float(np.nanmax(np.abs(ivc[ok] - ivp[ok])) * 100) if ok.any() else np.nan,
        "median_parity_resid_bps": float(1e4 * np.median(resid) / F),
        "max_parity_resid_bps": float(1e4 * resid.max() / F),
        "reason": "",
    }


# --------------------------------------------------------------------------
# The rate: reported, not relied upon
# --------------------------------------------------------------------------


def _ols_hc3(X: np.ndarray, y: np.ndarray):
    """OLS with HC3 heteroskedasticity-robust standard errors.

    HC3 rather than plain OLS because the parity residuals are emphatically not
    homoskedastic across strikes -- the wings are stale and the ATM is tight.
    """
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    omega = (e / np.clip(1 - h, 1e-8, None)) ** 2
    cov = XtX_inv @ (X.T * omega) @ X @ XtX_inv
    return beta, cov


def per_expiry_rate(pairs: pd.DataFrame, T: float, band_mask: np.ndarray | None = None) -> dict:
    """Per-expiry implied rate from parity, with an honest confidence interval.

    Returns OLS and Theil-Sen estimates. `r_identified` is True only if the 95%
    CI half-width is inside 200bp. On this data it is expected to be False for
    essentially every expiry -- which is the point of computing it.
    """
    K = pairs["strike"].to_numpy(float)
    y = (pairs["C"] - pairs["P"]).to_numpy(float)
    if band_mask is not None:
        K, y = K[band_mask], y[band_mask]
    n = len(K)
    out = {
        "r_hat": np.nan, "r_se": np.nan, "r_ci_lo": np.nan, "r_ci_hi": np.nan,
        "r_identified": False, "r_hat_theilsen": np.nan, "n_rate": n,
    }
    if n < 4 or T <= 0 or np.ptp(K) <= 0:
        return out

    # y = D*F - D*K  =>  slope = -D, intercept = D*F
    X = np.column_stack([np.ones(n), K])
    beta, cov = _ols_hc3(X, y)
    D_hat = -beta[1]
    se_D = float(np.sqrt(max(cov[1, 1], 0.0)))
    if D_hat <= 0:
        return out

    r_hat = -np.log(D_hat) / T
    # Delta method: r = -ln(D)/T  =>  dr/dD = -1/(D*T)
    se_r = se_D / (D_hat * T)
    d_lo, d_hi = D_hat - 1.96 * se_D, D_hat + 1.96 * se_D
    r_ci_lo = -np.log(d_hi) / T if d_hi > 0 else np.nan
    r_ci_hi = -np.log(d_lo) / T if d_lo > 0 else np.nan
    half = (r_ci_hi - r_ci_lo) / 2 if np.isfinite(r_ci_hi) and np.isfinite(r_ci_lo) else np.inf

    ts_slope = theilslopes(y, K)[0]
    r_ts = -np.log(-ts_slope) / T if -ts_slope > 0 else np.nan

    out.update({
        "r_hat": float(r_hat), "r_se": float(se_r),
        "r_ci_lo": float(r_ci_lo), "r_ci_hi": float(r_ci_hi),
        "r_identified": bool(half < cfg.R_IDENTIFIED_CI_HALFWIDTH),
        "r_hat_theilsen": float(r_ts) if np.isfinite(r_ts) else np.nan,
    })
    return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def estimate_forwards(chain: pd.DataFrame, futures: pd.DataFrame | None = None,
                      r: float = cfg.R_REF, quiet: bool = True) -> pd.DataFrame:
    """One row per slice: forward, rate diagnostics, and the acceptance status."""
    fut_map = {}
    if futures is not None and len(futures):
        fut_map = dict(zip(futures["slice_id"], futures["F_fut"]))

    rows = []
    for sid, g in chain.groupby("slice_id", sort=False):
        T = float(g["T"].iloc[0])
        S = float(g["undrlyg"].iloc[0])
        D = float(np.exp(-r * T))
        rec = {
            "slice_id": sid,
            "trade_date": g["trade_date"].iloc[0],
            "symbol": g["symbol"].iloc[0],
            "expiry": g["expiry"].iloc[0],
            "dte": int(g["dte"].iloc[0]),
            "T": T, "spot": S, "D": D, "r_used": r,
            "n_liquid": int(g["liq_pass"].sum()),
        }

        pairs = pair_slice(g)
        rec["n_paired"] = len(pairs)
        if len(pairs) < 4:
            rec.update({"F": np.nan, "status": "REJECT", "reason": "n_paired<4"})
            rows.append(rec)
            continue

        psf = per_strike_forwards(pairs, D)
        F0 = float(np.median(psf["F_j"]))
        rec["F_median"] = F0
        rec["F_iqr_bps"] = _iqr_bps(psf["F_j"].to_numpy(float), F0)

        fit = solve_forward(pairs, T, D, F0)
        rec.update({k: v for k, v in fit.items() if k != "reason"})

        # The band used for the forward is also the band used for the rate: both
        # questions are answered from the strikes that actually trade.
        K = pairs["strike"].to_numpy(float)
        sig_guess = fit.get("atm_iv_ce", np.nan)
        if not np.isfinite(sig_guess):
            sig_guess = 0.15
        band = _atm_band(K, F0, T, sig_guess)
        rec.update(per_expiry_rate(pairs, T, band))

        F = rec.get("F", np.nan)
        F_fut = fut_map.get(sid, np.nan)
        rec["F_fut"] = F_fut
        rec["F_vs_fut_bps"] = 1e4 * (F - F_fut) / F_fut if np.isfinite(F_fut) and F_fut > 0 else np.nan
        rec["carry"] = np.log(F / S) / T if np.isfinite(F) and F > 0 and S > 0 and T > 0 else np.nan
        rec["carry_fut"] = np.log(F_fut / S) / T if np.isfinite(F_fut) and F_fut > 0 and S > 0 else np.nan

        rec["status"], rec["reason"] = _adjudicate(rec, fit.get("reason", ""))
        rows.append(rec)

    cols_first = ["slice_id", "trade_date", "symbol", "expiry", "dte", "T",
                  "n_liquid", "n_paired", "n_band", "F", "F_median", "F_iqr_bps",
                  "F_fut", "F_vs_fut_bps", "r_used", "r_hat", "r_ci_lo", "r_ci_hi",
                  "r_identified", "atm_iv_ce", "atm_iv_pe", "atm_iv_gap_volpts",
                  "median_parity_resid_bps", "carry", "status", "reason"]
    out = pd.DataFrame(rows)
    ordered = [c for c in cols_first if c in out.columns] + [c for c in out.columns if c not in cols_first]
    return out[ordered]


def _adjudicate(rec: dict, solver_reason: str) -> tuple[str, str]:
    """Map a slice's diagnostics onto PASS / WARN / REJECT with a stated reason."""
    if not np.isfinite(rec.get("F", np.nan)):
        return "REJECT", solver_reason or "forward solve failed"

    reasons = []
    status = "PASS"

    if rec["dte"] < cfg.MIN_DTE:
        return "REJECT", f"dte<{cfg.MIN_DTE}"
    if rec.get("n_band", 0) < cfg.MIN_PAIRED_BAND:
        status, reasons = "WARN", reasons + [f"n_band={rec.get('n_band')}<{cfg.MIN_PAIRED_BAND}"]
    if rec.get("n_liquid", 0) < cfg.LOW_DOF_STRIKES:
        return "REJECT", f"n_liquid={rec.get('n_liquid')}<{cfg.LOW_DOF_STRIKES}"
    if rec.get("n_liquid", 0) < cfg.MIN_LIQUID_STRIKES:
        status, reasons = "WARN", reasons + ["low_dof"]

    iqr = rec.get("F_iqr_bps", np.nan)
    if np.isfinite(iqr):
        if iqr > cfg.WARN_F_IQR_BPS:
            return "REJECT", f"F_iqr={iqr:.1f}bps>{cfg.WARN_F_IQR_BPS}"
        if iqr > cfg.MAX_F_IQR_BPS:
            status, reasons = "WARN", reasons + [f"F_iqr={iqr:.1f}bps"]

    gap = rec.get("atm_iv_gap_volpts", np.nan)
    if np.isfinite(gap):
        if gap > cfg.WARN_ATM_IV_GAP_VOLPTS:
            return "REJECT", f"atm_iv_gap={gap:.2f}volpts>{cfg.WARN_ATM_IV_GAP_VOLPTS}"
        if gap > cfg.MAX_ATM_IV_GAP_VOLPTS:
            status, reasons = "WARN", reasons + [f"atm_iv_gap={gap:.2f}volpts"]

    fvf = rec.get("F_vs_fut_bps", np.nan)
    if np.isfinite(fvf):
        if abs(fvf) > cfg.WARN_F_VS_FUT_BPS:
            status, reasons = "WARN", reasons + [f"F_vs_fut={fvf:+.1f}bps"]
        elif abs(fvf) > cfg.MAX_F_VS_FUT_BPS:
            status, reasons = "WARN", reasons + [f"F_vs_fut={fvf:+.1f}bps"]

    return status, "; ".join(reasons)


# --------------------------------------------------------------------------
# Panel-pooled rate
# --------------------------------------------------------------------------


def carry_term_structure(forwards: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The quantity put-call parity actually identifies: net cost of carry.

    An index forward satisfies F = S*exp((r-q)T), so the forward pins down the
    NET carry (r - q) and cannot separate the funding rate from the dividend
    yield. Reporting a "risk-free rate implied by the options" would therefore be
    claiming an identification the data does not provide, on top of the
    per-expiry precision problem already documented in per_expiry_rate.

    carry = ln(F/S)/T is computed from two observables, so unlike the rate it is
    well determined. It is also independently checkable: for the three monthly
    expiries NSE lists a future, and ln(F_future/S)/T is a carry estimate that
    never touched the option chain. The agreement between the two is the check
    that matters, and it is what this function reports.

    (An earlier version of this module estimated a panel-pooled discount rate by
    minimising the call/put implied-vol gap over a near-ATM band. That estimator
    is unsound: C - P = D(F - K) carries information about D only through the
    F - K term, which the ATM band drives to zero by construction. It returned
    11.1% against a plausible funding rate near 6.5%. It has been removed rather
    than patched -- the surface is invariant to r anyway, see rate_sensitivity.)
    """
    ok = forwards[forwards["status"] != "REJECT"].copy()
    ok["carry_pct"] = 100 * ok["carry"]
    ok["carry_fut_pct"] = 100 * ok["carry_fut"]
    ok["dte_bucket"] = pd.cut(ok["dte"], list(cfg.TENOR_BUCKETS),
                              labels=["5-10d", "10-21d", "21-45d", "45-90d", "90d+"])

    tbl = (ok.groupby(["symbol", "dte_bucket"], observed=True)
           .agg(n=("carry_pct", "size"),
                carry_median=("carry_pct", "median"),
                carry_p25=("carry_pct", lambda s: np.nanpercentile(s, 25)),
                carry_p75=("carry_pct", lambda s: np.nanpercentile(s, 75)),
                carry_fut_median=("carry_fut_pct", "median"))
           .reset_index())

    m = ok[np.isfinite(ok["carry_fut_pct"])]
    d = (m["carry_pct"] - m["carry_fut_pct"]).abs()
    stats = {
        "n_with_future": int(len(m)),
        "median_abs_diff_pp": float(d.median()) if len(m) else np.nan,
        "p95_abs_diff_pp": float(np.nanpercentile(d, 95)) if len(m) else np.nan,
        "max_abs_diff_pp": float(d.max()) if len(m) else np.nan,
    }
    return tbl, stats


# --------------------------------------------------------------------------
# Rate invariance (V06b)
# --------------------------------------------------------------------------


def rate_sensitivity(chain: pd.DataFrame, futures: pd.DataFrame | None = None,
                     r_grid=cfg.R_SENSITIVITY_GRID) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit every slice across a range of assumed rates and measure the impact.

    This is the check that makes fixing r defensible: if the forward moves by a
    couple of bps and the implied vol by a hundredth of a vol point across
    r in [4%, 8%], then the parameter we cannot identify is also a parameter that
    does not matter, and that is a stronger statement than a fabricated estimate.
    """
    per_r = {}
    for r in r_grid:
        fw = estimate_forwards(chain, futures, r=float(r))
        per_r[float(r)] = fw.set_index("slice_id")

    base = per_r[float(r_grid[len(r_grid) // 2])]
    rows = []
    for r, fw in per_r.items():
        common = base.index.intersection(fw.index)
        dF = 1e4 * (fw.loc[common, "F"] - base.loc[common, "F"]) / base.loc[common, "F"]
        div = 100 * (fw.loc[common, "atm_iv_ce"] - base.loc[common, "atm_iv_ce"])
        adF, adiv = np.abs(dF), np.abs(div)
        rows.append({
            "r": r,
            "n_slices": len(common),
            "median_abs_dF_bps": float(np.nanmedian(adF)) if len(common) else np.nan,
            "p95_abs_dF_bps": float(np.nanpercentile(adF.dropna(), 95)) if adF.notna().any() else np.nan,
            "max_abs_dF_bps": float(np.nanmax(adF)) if len(common) else np.nan,
            "median_abs_dIV_volpts": float(np.nanmedian(adiv)) if len(common) else np.nan,
            "p95_abs_dIV_volpts": float(np.nanpercentile(adiv.dropna(), 95)) if adiv.notna().any() else np.nan,
            "max_abs_dIV_volpts": float(np.nanmax(adiv)) if len(common) else np.nan,
        })
    summary = pd.DataFrame(rows).sort_values("r").reset_index(drop=True)
    detail = pd.concat({r: fw for r, fw in per_r.items()}, names=["r"]).reset_index(level=0)
    return summary, detail


# --------------------------------------------------------------------------
# Quote assembly for the surface
# --------------------------------------------------------------------------


def build_quotes(chain: pd.DataFrame, forwards: pd.DataFrame) -> pd.DataFrame:
    """Per-strike implied vols on the OTM side, ready for SVI.

    The out-of-the-money leg is used because it is the liquid one and because
    deep in-the-money prices are dominated by intrinsic value, where vega/price
    goes to zero and the inversion is ill-conditioned. Inside a narrow band
    around the money the two legs are blended by vega*OI, and the residual
    call/put disagreement there is reported -- it is the same statistic the
    forward estimator drove to zero, so a well-estimated forward makes the blend
    nearly moot.

    This is also where filter F10 (no-arbitrage price bounds) is applied, since
    it needs the forward.
    """
    fw = forwards.set_index("slice_id")
    rows = []
    for sid, g in chain.groupby("slice_id", sort=False):
        if sid not in fw.index:
            continue
        rec = fw.loc[sid]
        F, D, T = rec["F"], rec["D"], rec["T"]
        if not np.isfinite(F) or rec["status"] == "REJECT":
            continue
        keep = g[g["liq_pass"]].copy()
        if keep.empty:
            continue
        keep["k"] = np.log(keep["strike"] / F)
        keep["otm"] = ((keep["cp"] == "CE") & (keep["k"] > 0)) | ((keep["cp"] == "PE") & (keep["k"] <= 0))
        iv, st = bsm.implied_vol(keep["settle"].to_numpy(float), F,
                                 keep["strike"].to_numpy(float), T, D, keep["cp"].to_numpy())
        keep["iv"] = iv
        keep["iv_status"] = st
        keep["vega"] = bsm.vega(F, keep["strike"].to_numpy(float), T, iv, D)
        keep["F"] = F
        keep["D"] = D
        rows.append(keep)

    if not rows:
        return pd.DataFrame()

    q = pd.concat(rows, ignore_index=True)
    q = q[np.isfinite(q["iv"]) & (q["iv_status"] <= 1)]

    # Collapse to one vol per strike: OTM leg outright, blended near the money.
    out = []
    for (sid, strike), g in q.groupby(["slice_id", "strike"], sort=False):
        near = abs(float(g["k"].iloc[0])) <= cfg.BLEND_BAND_K
        if near and len(g) == 2:
            w = (g["vega"] * np.maximum(g["oi"], 1.0)).to_numpy(float)
            w = w / w.sum() if w.sum() > 0 else np.full(len(g), 0.5)
            iv = float((w * g["iv"]).sum())
            src, gap = "blend", float(abs(g["iv"].iloc[0] - g["iv"].iloc[1]) * 100)
        else:
            pick = g[g["otm"]] if g["otm"].any() else g
            pick = pick.iloc[0]
            iv, src, gap = float(pick["iv"]), ("call" if pick["cp"] == "CE" else "put"), np.nan
        r0 = g.iloc[0]
        out.append({
            "slice_id": sid, "trade_date": r0["trade_date"], "symbol": r0["symbol"],
            "expiry": r0["expiry"], "T": r0["T"], "dte": r0["dte"],
            "strike": float(strike), "k": float(r0["k"]), "F": float(r0["F"]), "D": float(r0["D"]),
            "iv": iv, "w": iv * iv * float(r0["T"]),
            "vega": float(bsm.vega(r0["F"], strike, r0["T"], iv, r0["D"])),
            "oi": float(g["oi"].max()), "volume": float(g["volume"].max()),
            "iv_source": src, "blend_gap_volpts": gap,
        })
    return pd.DataFrame(out).sort_values(["slice_id", "strike"]).reset_index(drop=True)
