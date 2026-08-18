"""Calibrate Heston to the fitted surface's underlying market quotes.

What we calibrate to, and why
-----------------------------
To MARKET out-of-the-money implied volatilities -- the same filtered quotes that
fed the SVI fits -- vega-weighted, with each maturity carrying equal weight.

Not to SVI-fitted vols: that is calibrating a model to a model, and it launders
exactly the market noise the residual analysis exists to expose. Not to prices:
price space weights the at-the-money strikes by roughly two orders of magnitude
more than the wings, which would blind the fit to the skew Heston exists to
capture in the first place.

Everything is in forward space -- each maturity uses its own F and D from Phase 1
-- so neither the interest rate nor the dividend yield enters the calibration at
all. Correlation is NOT constrained to be negative; its sign is a result.

Feller
------
2*kappa*theta >= xi^2 is reported, never imposed. Equity index surfaces violate
it almost universally, and the model remains well posed without it: the variance
process still has a unique non-negative solution, only strict positivity fails,
and the Euler scheme floors variance at zero anyway. Imposing it would be a
modelling choice that degrades the fit, so we report the ratio and let the reader
judge.

Identifiability
---------------
kappa and xi are individually weak on an equity surface; roughly what a smile
pins down is kappa*theta, xi/sqrt(kappa), rho and v0. Rather than report a point
estimate that implies more precision than exists, we run many starts and report
the SPREAD of the parameters across every start that reached within 1% of the
best objective. That dispersion is the honest confidence statement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import qmc

from . import bsm
from . import config as cfg
from .cos import cos_price_heston
from .heston import HestonParams

BOUNDS = [(1e-4, 1.0),    # v0
          (0.10, 20.0),   # kappa
          (1e-4, 1.0),    # theta
          (0.01, 5.0),    # xi
          (-0.999, 0.99)]  # rho


def _model_ivs(x, slices):
    """Heston implied vols on each maturity's strike set. Used for REPORTING.

    Inverting is expensive, so it is not done inside the optimiser -- see
    `_objective`.
    """
    p = HestonParams(*x)
    out = []
    for s in slices:
        px = cos_price_heston(s["F"], s["K"], s["T"], s["D"], "PE", p)
        iv, st = bsm.implied_vol(px, s["F"], s["K"], s["T"], s["D"], "PE",
                                 bound_eps=0.0)
        out.append(np.where(st <= 1, iv, np.nan))
    return out


def _objective(x, slices):
    """Vega-scaled price residual, which is a first-order vol-point residual.

    The objective we want is in vol points, but inverting the model price to an
    implied volatility inside the optimiser costs more than the pricing itself --
    it dominated the runtime at roughly 25 s per start. Since

        sigma_model - sigma_market  ~  (P_model - P_market) / vega

    to first order, and vega is evaluated once at the MARKET implied volatility
    (so it is a fixed constant per strike and cannot distort the optimisation),
    the same objective is available without any inversion. The reported RMSE at
    the optimum is still computed from a genuine inversion, so the number that
    gets published is exact; only the search uses the approximation.
    """
    if not all(lo <= xi <= hi for xi, (lo, hi) in zip(x, BOUNDS)):
        return 1e9
    p = HestonParams(*x)
    tot, nT = 0.0, len(slices)
    try:
        for s in slices:
            px = cos_price_heston(s["F"], s["K"], s["T"], s["D"], "PE", p)
            if not np.all(np.isfinite(px)):
                return 1e9
            r = (px - s["px_mkt"]) / s["vega_mkt"] * 100.0
            tot += float(np.sum(s["w"] * r ** 2) / np.sum(s["w"])) / nT
    except Exception:
        return 1e9
    return tot if np.isfinite(tot) else 1e9


def calibrate(slices: list[dict], n_starts: int = 16, seed: int = cfg.SEED):
    """Fit one Heston parameter set to a whole surface (all maturities at once).

    Each slice is a dict with F, D, T, K, iv, vega.
    """
    slices = sorted(slices, key=lambda s: s["T"])
    for s in slices:
        s["K"] = np.asarray(s["K"], float)
        s["iv"] = np.asarray(s["iv"], float)
        # Market price and vega at the market implied volatility: both fixed
        # throughout the search, so the vega-scaled residual is a stable proxy
        # for the vol-point residual.
        s["px_mkt"] = bsm.black76(s["F"], s["K"], s["T"], s["iv"], s["D"], "PE")
        vm = bsm.vega(s["F"], s["K"], s["T"], s["iv"], s["D"])
        s["vega_mkt"] = np.where(np.isfinite(vm) & (vm > 1e-8), vm, np.nan)
        good = np.isfinite(s["vega_mkt"]) & np.isfinite(s["px_mkt"])
        for key in ("K", "iv", "px_mkt", "vega_mkt"):
            s[key] = s[key][good]
        v = np.asarray(s["vega"], float)[good]
        v = np.where(np.isfinite(v) & (v > 0), v, 1.0)
        s["vega"] = v
        s["w"] = v / v.sum()

    # Sobol starts: a low-discrepancy design covers the box far more evenly than
    # independent uniforms, which matters when the objective has a long flat
    # valley in (kappa, xi).
    # Sobol wants a power of two for its balance properties; round up and trim.
    m = int(np.ceil(np.log2(max(n_starts, 2))))
    eng = qmc.Sobol(d=5, scramble=True, seed=seed)
    pts = eng.random_base2(m)[:n_starts]
    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])
    starts = lo + pts * (hi - lo)
    atm = float(np.interp(0.0, slices[0]["K"] / slices[0]["F"] - 1.0, slices[0]["iv"])) \
        if len(slices[0]["K"]) else 0.15
    starts[0] = np.array([atm ** 2, 2.0, atm ** 2, 0.6, -0.6])

    results = []
    for x0 in starts:
        try:
            r = minimize(_objective, x0, args=(slices,), method="L-BFGS-B",
                         bounds=BOUNDS, options={"maxiter": 300, "eps": 1e-6})
            if np.isfinite(r.fun) and r.fun < 1e8:
                results.append((float(r.fun), np.asarray(r.x, float)))
        except Exception:
            continue
    if not results:
        return None, {"status": "FAIL", "reason": "no start converged"}

    results.sort(key=lambda t: t[0])
    J, x = results[0]
    p = HestonParams(*x)

    basin = [xx for f, xx in results if f <= J * 1.01]
    B = np.array(basin) if basin else np.array([x])
    names = ["v0", "kappa", "theta", "xi", "rho"]
    spread = {f"{n}_spread": float(B[:, i].max() - B[:, i].min()) for i, n in enumerate(names)}
    rel = {}
    for i, n in enumerate(names):
        mu = float(np.mean(np.abs(B[:, i])))
        rel[f"{n}_relspread"] = float((B[:, i].max() - B[:, i].min()) / mu) if mu > 0 else np.nan

    model = _model_ivs(x, slices)
    per = []
    for m, s in zip(model, slices):
        ok = np.isfinite(m)
        r = (m[ok] - s["iv"][ok]) * 100.0
        w = s["w"][ok]
        per.append({"T": s["T"], "dte": s.get("dte", np.nan), "n": int(ok.sum()),
                    "rmse_volpts": float(np.sqrt(np.sum(w * r ** 2) / np.sum(w))),
                    "bias_volpts": float(np.sum(w * r) / np.sum(w))})
    per = pd.DataFrame(per)

    info = {
        "status": "OK", "J": J, "n_starts": len(results), "n_basin": len(basin),
        "rmse_volpts": float(np.sqrt(np.mean(per["rmse_volpts"] ** 2))),
        "rmse_worst_maturity": float(per["rmse_volpts"].max()),
        "rmse_shortest": float(per["rmse_volpts"].iloc[0]),
        "rmse_longest": float(per["rmse_volpts"].iloc[-1]),
        "n_maturities": len(slices),
    }
    info.update(p.as_dict())
    info.update(spread)
    info.update(rel)
    return p, {"info": info, "per_maturity": per, "basin": B}


def slices_from_quotes(quotes: pd.DataFrame, forwards: pd.DataFrame,
                       date, symbol) -> list[dict]:
    fw = forwards.set_index("slice_id")
    g = quotes[(quotes["trade_date"] == date) & (quotes["symbol"] == symbol)]
    out = []
    for sid, gg in g.groupby("slice_id", sort=False):
        if sid not in fw.index or len(gg) < cfg.MIN_LIQUID_STRIKES:
            continue
        r = fw.loc[sid]
        out.append({"slice_id": sid, "T": float(r["T"]), "dte": int(r["dte"]),
                    "F": float(r["F"]), "D": float(r["D"]),
                    "K": gg["strike"].to_numpy(float),
                    "iv": gg["iv"].to_numpy(float),
                    "vega": gg["vega"].to_numpy(float)})
    return sorted(out, key=lambda s: s["T"])
