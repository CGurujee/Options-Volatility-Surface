"""Monte Carlo engines, used to cross-validate the analytic pricers.

Two engines, for two different purposes.

`mc_bsm` simulates the terminal forward EXACTLY, S_T = F exp(-sigma^2 T/2 +
sigma sqrt(T) Z). It therefore has no discretisation bias by construction, which
makes the comparison against Black-76 a clean test of the estimator machinery
alone -- the antithetic pairing, the control variate, and above all the standard
error. Any disagreement there is a bug in the harness, not in a scheme.

`mc_heston_euler` simulates the variance process with a full-truncation Euler
scheme: the variance is floored at zero wherever it appears, in both the drift
and the diffusion. Equity index calibrations essentially always violate the
Feller condition, and under Feller violation this scheme IS biased at practical
step sizes. That bias is not assumed away -- `dt_bias_study` measures it by
refining dt and reports it alongside the agreement statistics. (Andersen's
quadratic-exponential scheme, which is near-unbiased at dt = 1/252 because it
moment-matches the exact non-central chi-squared transition, is the natural
upgrade and is left as future work.)

How agreement is claimed
------------------------
Never as a bare price difference. For each contract we report

    z = (P_analytic - P_MC) / SE_MC

and summarise with max|z|, the fraction beyond 1.96, and sum(z^2) against its
chi-squared distribution. A 2 bps agreement means nothing if the Monte Carlo
standard error is 3 bps, and means the analytic price is WRONG if the standard
error is 0.1 bps. The z-statistic is the only framing in which the claim is
falsifiable.

One subtlety that silently invalidates such claims: with antithetic sampling the
independent unit is the PAIR, not the path. Computing the standard error over
paths rather than over pair means understates it by up to sqrt(2). The estimators
below therefore reduce to pair means first, and a unit test asserts it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import bsm
from . import config as cfg
from .heston import HestonParams


def _summarise(payoffs_pairs: np.ndarray, D: float) -> tuple[float, float]:
    """Discounted mean and standard error, treating each antithetic pair as one draw."""
    m = payoffs_pairs.mean(axis=0)
    price = D * float(m.mean())
    se = D * float(m.std(ddof=1) / np.sqrt(len(m)))
    return price, se


def mc_bsm(F, K, T: float, D: float, cp, sigma: float,
           n_pairs: int = cfg.MC_N_PAIRS, seed: int = cfg.SEED) -> pd.DataFrame:
    """Exact terminal simulation under Black-76, antithetic."""
    K = np.atleast_1d(np.asarray(K, float))
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_pairs)
    Zs = np.stack([Z, -Z])                              # (2, n_pairs)
    ST = float(F) * np.exp(-0.5 * sigma ** 2 * T + sigma * np.sqrt(T) * Zs)

    cps = np.broadcast_to(np.asarray(cp), K.shape)
    rows = []
    for i, k in enumerate(K):
        s = 1.0 if str(cps.ravel()[i]) in ("CE", "C", "1") else -1.0
        pay = np.maximum(s * (ST - k), 0.0)
        price, se = _summarise(pay, D)
        ref = float(bsm.black76(F, k, T, sigma, D, "CE" if s > 0 else "PE"))
        rows.append({"K": float(k), "cp": str(cps.ravel()[i]), "price_mc": price,
                     "se": se, "price_ref": ref, "diff": price - ref,
                     "z": (ref - price) / se if se > 0 else np.nan,
                     "diff_bps": 1e4 * (ref - price) / float(F),
                     "se_bps": 1e4 * se / float(F)})
    return pd.DataFrame(rows)


def mc_heston_euler(F, K, T: float, D: float, cp, p: HestonParams,
                    n_pairs: int = cfg.MC_N_PAIRS, dt: float | None = None,
                    seed: int = cfg.SEED) -> pd.DataFrame:
    """Full-truncation Euler on (v, z), antithetic, common random numbers.

    Full truncation means v is replaced by max(v, 0) wherever it is used but the
    state itself is allowed to go negative between steps; this is the variant with
    the smallest bias among the simple Euler treatments of the CIR process.

    One path set prices every strike, so the simulated smile is smooth and the
    whole slice costs one simulation.
    """
    K = np.atleast_1d(np.asarray(K, float))
    dt = dt if dt is not None else 1.0 / cfg.MC_STEPS_PER_YEAR
    n_steps = max(int(np.ceil(T / dt)), 1)
    h = T / n_steps

    rng = np.random.default_rng(seed)
    v = np.full((2, n_pairs), p.v0)
    z = np.zeros((2, n_pairs))
    sq = np.sqrt(h)
    rho_c = np.sqrt(max(1.0 - p.rho ** 2, 0.0))

    for _ in range(n_steps):
        z1 = rng.standard_normal(n_pairs)
        z2 = rng.standard_normal(n_pairs)
        # Antithetic: the second row uses the negated normals.
        Z1 = np.stack([z1, -z1])
        Z2 = np.stack([z2, -z2])
        dW_v = sq * Z1
        dW_s = sq * (p.rho * Z1 + rho_c * Z2)

        v_pos = np.maximum(v, 0.0)
        rv = np.sqrt(v_pos)
        z = z - 0.5 * v_pos * h + rv * dW_s
        v = v + p.kappa * (p.theta - v_pos) * h + p.xi * rv * dW_v

    ST = float(F) * np.exp(z)
    mart = float(ST.mean() / float(F) - 1.0)
    mart_se = float((ST.mean(axis=0) / float(F)).std(ddof=1) / np.sqrt(n_pairs))

    cps = np.broadcast_to(np.asarray(cp), K.shape)
    rows = []
    for i, k in enumerate(K):
        s = 1.0 if str(cps.ravel()[i]) in ("CE", "C", "1") else -1.0
        pay = np.maximum(s * (ST - k), 0.0)
        price, se = _summarise(pay, D)
        rows.append({"K": float(k), "cp": str(cps.ravel()[i]), "price_mc": price,
                     "se": se, "n_steps": n_steps, "dt": h,
                     "martingale_err": mart, "martingale_se": mart_se})
    return pd.DataFrame(rows)


def compare(analytic: np.ndarray, mc: pd.DataFrame, F: float) -> pd.DataFrame:
    """Attach the analytic price and the z-statistic to a Monte Carlo table."""
    out = mc.copy()
    out["price_ref"] = np.asarray(analytic, float).ravel()
    out["diff"] = out["price_ref"] - out["price_mc"]
    out["z"] = np.where(out["se"] > 0, out["diff"] / out["se"], np.nan)
    out["diff_bps"] = 1e4 * out["diff"] / F
    out["se_bps"] = 1e4 * out["se"] / F
    return out


def agreement_stats(df: pd.DataFrame) -> dict:
    """Summarise a z-column as a falsifiable claim rather than a bare difference."""
    from scipy.stats import chi2

    z = df["z"].to_numpy(float)
    z = z[np.isfinite(z)]
    n = len(z)
    if n == 0:
        return {"n": 0}
    s = float(np.sum(z ** 2))
    return {
        "n": n,
        "max_abs_z": float(np.max(np.abs(z))),
        "frac_beyond_1.96": float(np.mean(np.abs(z) > 1.96)),
        "sum_z2": s,
        "sum_z2_over_n": s / n,
        "chi2_p": float(chi2.sf(s, n)),
        "median_diff_bps": float(df["diff_bps"].abs().median()),
        "median_se_bps": float(df["se_bps"].median()),
        "max_abs_diff_bps": float(df["diff_bps"].abs().max()),
    }


def dt_bias_study(F, K, T: float, D: float, p: HestonParams, ref: np.ndarray,
                  dt_grid=cfg.MC_DT_GRID, n_pairs: int = 40_000,
                  seed: int = cfg.SEED) -> pd.DataFrame:
    """Measure the Euler discretisation bias by refining dt.

    Reporting this is what makes the choice of a biased scheme honest: the bias is
    quantified against the analytic price and shown to shrink with dt, rather than
    being assumed negligible.
    """
    rows = []
    for dt in dt_grid:
        mc = mc_heston_euler(F, K, T, D, "PE", p, n_pairs=n_pairs, dt=dt, seed=seed)
        c = compare(ref, mc, float(F))
        rows.append({
            "dt": dt, "n_steps": int(c["n_steps"].iloc[0]),
            "mean_bias_bps": float(c["diff_bps"].mean()),
            "median_abs_bias_bps": float(c["diff_bps"].abs().median()),
            "median_se_bps": float(c["se_bps"].median()),
            # The ratio is the interpretable quantity: a bias that is small
            # relative to the Monte Carlo standard error has not been measured at
            # all, it has merely not been detected.
            "median_abs_bias_over_se": float((c["diff_bps"].abs() / c["se_bps"]).median()),
            "max_abs_z": float(c["z"].abs().max()),
            "martingale_err_bps": 1e4 * float(mc["martingale_err"].iloc[0]),
        })
    return pd.DataFrame(rows)
