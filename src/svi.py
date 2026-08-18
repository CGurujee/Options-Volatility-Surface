"""Raw SVI slice fitting under Gatheral's no-butterfly condition.

Parameterisation
----------------
    w(k) = a + b * ( rho*(k-m) + sqrt((k-m)^2 + sigma^2) )

with w the total implied variance sigma_BS^2 * T and k = ln(K/F). Both
derivatives are closed form, so nothing in the arbitrage check is ever computed
by finite difference:

    w'(k)  = b * ( rho + y/s )                y = k-m,  s = sqrt(y^2+sigma^2)
    w''(k) = b * sigma^2 / s^3

No butterfly arbitrage
----------------------
Gatheral's function

    g(k) = (1 - k*w'/(2w))^2 - (w'^2/4)*(1/w + 1/4) + w''/2

is proportional to the risk-neutral density of k:

    p(k) = g(k) / sqrt(2*pi*w) * exp(-d2(k)^2 / 2),   d2 = -k/sqrt(w) - sqrt(w)/2

so g(k) >= 0 for all k is exactly the statement that the density is non-negative,
i.e. that no butterfly spread has negative value. We test it on a dense grid and
ALSO integrate the density, because "min g >= 0" cannot detect an algebra error
in g itself whereas "the density integrates to one" can.

Calibration
-----------
Direct five-parameter least squares on SVI is multi-modal along a nearly flat
(m, sigma) ridge, and different seeds land in different basins. The quasi-explicit
reduction (Zeliade / De Marco-Martini) removes that: substituting

    y = (k-m)/sigma,  z = sqrt(y^2+1)   =>   w = a + d*y + c*z,   d = b*rho*sigma, c = b*sigma

makes the problem LINEAR in (a, d, c) for fixed (m, sigma). What remains is a
two-dimensional search over (m, sigma) wrapping a small convex inner problem,
which is both faster and far more reliable than a five-dimensional local solve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import config as cfg


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def w(self, k):
        k = np.asarray(k, float)
        y = k - self.m
        return self.a + self.b * (self.rho * y + np.sqrt(y * y + self.sigma ** 2))

    def dw(self, k):
        y = np.asarray(k, float) - self.m
        s = np.sqrt(y * y + self.sigma ** 2)
        return self.b * (self.rho + y / s)

    def d2w(self, k):
        y = np.asarray(k, float) - self.m
        s = np.sqrt(y * y + self.sigma ** 2)
        return self.b * self.sigma ** 2 / s ** 3

    def iv(self, k, T):
        return np.sqrt(np.maximum(self.w(k), 0.0) / T)

    def g(self, k):
        """Gatheral's no-butterfly function; g >= 0 everywhere <=> no arbitrage."""
        k = np.asarray(k, float)
        w = np.maximum(self.w(k), 1e-12)
        wp, wpp = self.dw(k), self.d2w(k)
        return (1 - k * wp / (2 * w)) ** 2 - (wp ** 2 / 4) * (1 / w + 0.25) + wpp / 2

    def density(self, k):
        """Risk-neutral density of k = ln(K/F), up to the exact SVI expression."""
        k = np.asarray(k, float)
        w = np.maximum(self.w(k), 1e-12)
        sw = np.sqrt(w)
        d2 = -k / sw - sw / 2
        return self.g(k) / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2 ** 2)

    def jw(self, T: float) -> dict:
        """SVI-JW reparameterisation: the interpretable view of the same slice.

        Raw (a,b,rho,m,sigma) is not readable; these five are. v is ATM variance,
        psi the ATM skew, p and c the put and call wing slopes, vtilde the minimum
        variance.
        """
        w0 = float(self.w(0.0))
        if not np.isfinite(w0) or w0 <= 0:
            # ATM total variance non-positive: the JW view is undefined. Report
            # NaN rather than a warning-laden number; min_g will have flagged the
            # slice anyway.
            return {"v_t": np.nan, "psi_t": np.nan, "p_t": np.nan,
                    "c_t": np.nan, "vtilde_t": np.nan}
        v = w0 / T
        sq = np.sqrt(w0)
        psi = float(self.b / (2 * sq) * (self.rho - (-self.m) / np.sqrt(self.m ** 2 + self.sigma ** 2)))
        p = float(self.b * (1 - self.rho) / sq)
        c = float(self.b * (1 + self.rho) / sq)
        vt = float((self.a + self.b * self.sigma * np.sqrt(1 - self.rho ** 2)) / T)
        return {"v_t": v, "psi_t": psi, "p_t": p, "c_t": c, "vtilde_t": vt}

    def as_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "rho": self.rho, "m": self.m, "sigma": self.sigma}


def kgrid(k_obs, n: int = cfg.SVI_KGRID_N, pad: float = 0.0) -> np.ndarray:
    lo, hi = float(np.min(k_obs)) - pad, float(np.max(k_obs)) + pad
    return np.linspace(lo, hi, n)


def min_g(p: SVIParams, k_obs, pad: float = 0.0,
          n: int = cfg.SVI_KGRID_N) -> tuple[float, float]:
    """Worst value of g over a range, and where it occurs.

    The range matters, and the default is deliberately the observed strike range
    rather than something wider. A fitted SVI slice says nothing reliable about
    moneyness levels at which no option trades, and its asymptotic wings are
    governed by Lee's bound rather than by the data. Measured on this panel:

        evaluation range                slices with min_g < 0
        observed strikes                         1.3%
        observed +/- 0.05                        4.8%
        observed +/- 0.25                       33.3%
        k = +/-2, +/-5                          78.2%

    Judging the fit on the last row would report an arbitrage rate of 78% for a
    surface that is arbitrage-free everywhere anyone could trade it. The wide
    ranges are still computed and published as diagnostics -- see `min_g_far` --
    but the gate is the range where quotes exist.
    """
    grid = kgrid(k_obs, n=n, pad=pad)
    g = p.g(grid)
    i = int(np.argmin(g))
    return float(g[i]), float(grid[i])


def min_g_far(p: SVIParams) -> float:
    """g at k = +/-2, +/-5: the extrapolation diagnostic, reported not gated."""
    return float(np.min(p.g(np.array([-5.0, -2.0, 2.0, 5.0]))))


def density_integral(p: SVIParams, n: int = 4001,
                     lo: float | None = None, hi: float | None = None) -> float:
    """Simpson integral of the risk-neutral density; should be 1.

    This is the independent check on g: a sign or algebra error in g would still
    pass a 'min g >= 0' test but would not integrate to one.

    The integration range is scaled to the slice's own width rather than fixed.
    Under the risk-neutral measure k has mean about -w/2 and standard deviation
    sqrt(w), and w spans four orders of magnitude across this panel -- a one-week
    slice has sqrt(w) ~ 0.015. A fixed [-6, 6] window with uniform spacing puts
    only a handful of nodes across such a peak, and Simpson's rule then returns
    values as far from one as 0.45. That is a quadrature failure, not a model
    defect, and it would have been reported as an arbitrage violation.
    """
    if n % 2 == 0:
        n += 1
    w0 = float(max(p.w(0.0), 1e-12))
    if lo is None or hi is None:
        # 30 standard deviations, not the 4-6 a lognormal would need. SVI wings
        # grow linearly in |k|, so the implied density has far heavier tails than
        # lognormal: measured on a b=0.20 slice the integral reaches 0.9964 at
        # 8 sd, 0.9994 at 12 sd, and only 0.99998 at 20 sd. Truncating early
        # would report a fat-tailed but perfectly valid density as an arbitrage.
        half = max(30.0 * np.sqrt(w0), 0.05)
        lo, hi = -half - 0.5 * w0, half - 0.5 * w0
    k = np.linspace(lo, hi, n)
    y = p.density(k)
    if not np.all(np.isfinite(y)):
        return float("nan")
    h = (hi - lo) / (n - 1)
    return float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-2:2].sum()))


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def _inner(y: np.ndarray, z: np.ndarray, w: np.ndarray, sw: np.ndarray,
           sigma: float, w_max: float):
    """Weighted least squares for (a, d, c) at fixed (m, sigma).

    Linear objective over a convex feasible set:
        c >= 0, |d| <= c            (b >= 0, |rho| <= 1)
        c + |d| <= 2*sigma          (Lee's bound b(1+|rho|) <= 2 in total variance)
        a + sqrt(c^2 - d^2) >= 0    (min_k w >= 0; concave on the cone |d| <= c)
        a <= w_max
    The unconstrained solution is tried first because it is a 3x3 solve and is
    feasible for the overwhelming majority of slices.
    """
    X = np.column_stack([np.ones_like(y), y, z])
    Xw = X * sw[:, None]
    yw = w * sw
    try:
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    except np.linalg.LinAlgError:
        return None

    def feasible(b):
        a_, d_, c_ = b
        return (c_ >= -1e-12 and abs(d_) <= c_ + 1e-12
                and c_ + abs(d_) <= 2 * sigma + 1e-12
                and a_ + np.sqrt(max(c_ ** 2 - d_ ** 2, 0.0)) >= -1e-12
                and a_ <= w_max + 1e-12)

    if feasible(beta):
        return beta

    def obj(b):
        r = Xw @ b - yw
        return float(r @ r)

    cons = [
        {"type": "ineq", "fun": lambda b: b[2]},
        {"type": "ineq", "fun": lambda b: b[2] - abs(b[1])},
        {"type": "ineq", "fun": lambda b: 2 * sigma - b[2] - abs(b[1])},
        {"type": "ineq", "fun": lambda b: b[0] + np.sqrt(max(b[2] ** 2 - b[1] ** 2, 0.0))},
        {"type": "ineq", "fun": lambda b: w_max - b[0]},
    ]
    start = np.array([max(min(beta[0], w_max), 0.0), 0.0, min(max(beta[2], 1e-8), 2 * sigma)])
    res = minimize(obj, start, method="SLSQP", constraints=cons,
                   options={"maxiter": 80, "ftol": 1e-14})
    return res.x if res.success else None


def _unpack(beta, m: float, sigma: float) -> SVIParams | None:
    a, d, c = beta
    b = c / sigma
    if b <= 1e-12:
        return SVIParams(float(a), 0.0, 0.0, float(m), float(sigma))
    rho = float(np.clip(d / c, -0.999999, 0.999999)) if c > 0 else 0.0
    return SVIParams(float(a), float(b), rho, float(m), float(sigma))


def _wrmse_volpts(p: SVIParams, k, iv_mkt, T, weights) -> float:
    """Vega-weighted RMSE in vol points -- the number the fit is judged on."""
    model = p.iv(k, T)
    r = (model - iv_mkt) * 100
    return float(np.sqrt(np.sum(weights * r ** 2) / np.sum(weights)))


def fit_svi_slice(k, iv_mkt, T, vega=None, polish: bool = True) -> tuple[SVIParams | None, dict]:
    """Fit one slice. Returns (params, diagnostics)."""
    k = np.asarray(k, float)
    iv_mkt = np.asarray(iv_mkt, float)
    good = np.isfinite(k) & np.isfinite(iv_mkt) & (iv_mkt > 0)
    k, iv_mkt = k[good], iv_mkt[good]
    n = len(k)
    info = {"n": n, "status": "REJECT", "reason": "", "polish_used": "no"}
    if n < 5:
        info["reason"] = f"n={n}<5"
        return None, info

    w_mkt = iv_mkt ** 2 * T
    v = np.ones(n) if vega is None else np.asarray(vega, float)[good]
    v = np.where(np.isfinite(v) & (v > 0), v, np.nanmedian(v[v > 0]) if np.any(v > 0) else 1.0)

    # Weighting: the objective we care about is vol points, but the inner problem
    # is linear in total-variance space. dw = 2*sigma*T*dsigma, so weighting w-space
    # residuals by (vega / (2*sigma*T))^2 makes the linear fit first-order equivalent
    # to a vega-weighted vol-point fit while keeping it linear.
    wt = (v / (2 * np.maximum(iv_mkt, 1e-6) * T)) ** 2
    wt = wt / wt.sum()
    sw = np.sqrt(wt)
    w_max = float(np.max(w_mkt)) * 1.5

    def outer(params):
        m, log_sigma = params
        sigma = float(np.exp(log_sigma))
        if not (1e-4 < sigma < 10.0):
            return 1e12
        y = (k - m) / sigma
        z = np.sqrt(y * y + 1.0)
        beta = _inner(y, z, w_mkt, sw, sigma, w_max)
        if beta is None:
            return 1e12
        X = np.column_stack([np.ones_like(y), y, z])
        r = (X @ beta - w_mkt) * sw
        return float(r @ r)

    # Coarse grid, then Nelder-Mead. The grid is what makes this robust to the
    # flat (m, sigma) ridge that defeats a single local solve.
    ms = np.linspace(k.min() - 0.10, k.max() + 0.10, 11)
    ls = np.log(np.logspace(-3, 0.3, 11))
    best, best_x = np.inf, None
    for m in ms:
        for l in ls:
            f = outer((m, l))
            if f < best:
                best, best_x = f, (m, l)
    if best_x is None:
        info["reason"] = "no feasible (m,sigma) on the grid"
        return None, info

    res = minimize(outer, np.array(best_x), method="Nelder-Mead",
                   options={"maxiter": 400, "xatol": 1e-8, "fatol": 1e-14})
    x = res.x if res.fun < best else np.array(best_x)

    m, sigma = float(x[0]), float(np.exp(x[1]))
    y = (k - m) / sigma
    z = np.sqrt(y * y + 1.0)
    beta = _inner(y, z, w_mkt, sw, sigma, w_max)
    if beta is None:
        info["reason"] = "inner problem infeasible at the optimum"
        return None, info
    p = _unpack(beta, m, sigma)

    info["rmse_volpts_qe"] = _wrmse_volpts(p, k, iv_mkt, T, wt)
    g0, _ = min_g(p, k, pad=cfg.SVI_POLISH_PAD)
    info["min_g_qe"] = g0

    # Constrained polish: re-optimise all five parameters against the exact
    # vol-point objective, with g(k) >= 0 imposed explicitly on a grid. If it
    # fails we keep the quasi-explicit fit and report the violation rather than
    # hiding it.
    # Repair pass, only where the quasi-explicit fit is actually arbitrageable.
    #
    # A penalty formulation with L-BFGS-B is used rather than SLSQP with one
    # inequality per grid point. SLSQP started from an infeasible point failed to
    # converge on 258 of 477 slices here, and when it did converge it could
    # return a degenerate flat slice (b -> 0, for which g == 1 identically and
    # every constraint is slack) that fitted a 25%-to-12% skew at 13.3 vol points
    # of error. A smooth penalty ramped over several rounds is better behaved and
    # keeps the fit anchored to the data.
    rmse0 = info["rmse_volpts_qe"]
    if polish and g0 < cfg.SVI_G_TOL:
        grid = kgrid(k, n=121, pad=cfg.SVI_POLISH_PAD)
        w_max_b = max(2.0, float(np.max(w_mkt)) * 4)

        def unpack(v5):
            return SVIParams(float(v5[0]), float(abs(v5[1])),
                             float(np.clip(v5[2], -0.999, 0.999)),
                             float(v5[3]), float(abs(v5[4])))

        def obj_pen(v5, pen):
            q = unpack(v5)
            model = q.iv(k, T)
            if not np.all(np.isfinite(model)):
                return 1e12
            sse = float(np.sum(wt * ((model - iv_mkt) * 100) ** 2))
            viol = np.minimum(q.g(grid) - 1e-6, 0.0)
            lee = min(cfg.SVI_LEE_BOUND - q.b * (1 + abs(q.rho)), 0.0)
            return sse + pen * (float(np.sum(viol ** 2)) + lee ** 2)

        bnds = [(-w_max_b, w_max_b), (0.0, cfg.SVI_LEE_BOUND), (-0.999, 0.999),
                (float(k.min()) - 0.5, float(k.max()) + 0.5), (1e-4, 5.0)]
        x = np.array([p.a, p.b, p.rho, p.m, p.sigma], float)
        for pen in (1e1, 1e3, 1e5, 1e7):
            try:
                r5 = minimize(obj_pen, x, args=(pen,), method="L-BFGS-B",
                              bounds=bnds, options={"maxiter": 300})
                if np.isfinite(r5.fun):
                    x = r5.x
            except Exception:  # pragma: no cover - solver robustness
                break
        q = unpack(x)
        gq, _ = min_g(q, k, pad=cfg.SVI_POLISH_PAD)
        rmse1 = _wrmse_volpts(q, k, iv_mkt, T, wt)
        # Repairing an arbitrage is worth some fit error, but not unlimited: a
        # flat slice is arbitrage-free and useless.
        if gq >= cfg.SVI_G_TOL and rmse1 <= max(rmse0 * 3.0, rmse0 + 0.50):
            p, info["polish_used"] = q, "repaired"
        else:
            info["polish_used"] = "repair_failed"
        info["polish_drmse"] = float(rmse1 - rmse0)
    elif polish:
        info["polish_used"] = "not_needed"

    g1, kmin_g = min_g(p, k)                       # gate: observed strike range
    g_pad, _ = min_g(p, k, pad=cfg.SVI_POLISH_PAD)  # small extrapolation margin
    g_ext, _ = min_g(p, k, pad=cfg.SVI_KGRID_PAD)   # wide extrapolation diagnostic
    info.update({
        "rmse_volpts": _wrmse_volpts(p, k, iv_mkt, T, wt),
        "rmse_volpts_unw": float(np.sqrt(np.mean(((p.iv(k, T) - iv_mkt) * 100) ** 2))),
        "max_abs_resid_volpts": float(np.max(np.abs((p.iv(k, T) - iv_mkt) * 100))),
        "min_g": g1, "argmin_g": kmin_g,
        "min_g_pad": g_pad, "min_g_ext": g_ext, "min_g_far": min_g_far(p),
        "density_integral": density_integral(p),
        "k_min": float(k.min()), "k_max": float(k.max()),
    })
    info["status"] = "OK" if g1 >= cfg.SVI_G_TOL else "ARB"
    if info["status"] == "ARB":
        info["reason"] = f"min_g={g1:.2e}"
    return p, info


def fit_all_slices(quotes, forwards, min_strikes: int = cfg.LOW_DOF_STRIKES):
    """Fit every admitted slice. Returns (params by slice_id, diagnostics frame)."""
    import pandas as pd

    fw = forwards.set_index("slice_id")
    params, rows = {}, []
    for sid, g in quotes.groupby("slice_id", sort=False):
        if sid not in fw.index:
            continue
        rec = fw.loc[sid]
        T = float(rec["T"])
        if len(g) < min_strikes:
            rows.append({"slice_id": sid, "symbol": rec["symbol"], "expiry": rec["expiry"],
                         "dte": int(rec["dte"]), "T": T, "n": len(g),
                         "status": "REJECT", "reason": f"n={len(g)}<{min_strikes}"})
            continue
        p, info = fit_svi_slice(g["k"].to_numpy(float), g["iv"].to_numpy(float), T,
                                g["vega"].to_numpy(float))
        row = {"slice_id": sid, "trade_date": rec["trade_date"], "symbol": rec["symbol"],
               "expiry": rec["expiry"], "dte": int(rec["dte"]), "T": T}
        row.update(info)
        if p is not None:
            params[sid] = p
            row.update(p.as_dict())
            row.update(p.jw(T))
            row["low_dof"] = len(g) < cfg.MIN_LIQUID_STRIKES
        rows.append(row)
    return params, pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Calendar arbitrage
# --------------------------------------------------------------------------


def calendar_check(params: dict, meta, n: int = 201,
                   k_lo_ext: float = -0.25, k_hi_ext: float = 0.25):
    """Total variance must be non-decreasing in maturity at every fixed k.

    Checked between consecutive maturities of the same (date, symbol). The
    headline test runs on the OVERLAP of the two slices' observed strike ranges,
    which is the region where both curves are supported by quotes.

    That distinction is not cosmetic. The liquidity filter's wing cut scales with
    sqrt(T), so an 8-day slice carries strikes only out to |k| ~ 0.08 while a
    90-day slice reaches |k| ~ 0.25. Testing both on a fixed +/-0.25 grid compares
    a fitted curve against another curve's extrapolation over most of the range,
    and two SVI curves extrapolated past their data will generally cross. On this
    panel that produced violations in 70% of maturity pairs, of which 98% sat at
    |k| > 0.15 and the median was exactly at the grid edge -- an artifact of the
    grid, not an arbitrage in the market.

    `min_dw_ext` retains the wide-grid result so the extrapolation behaviour is
    still visible, but it is reported rather than gated.
    """
    import pandas as pd

    ext = np.linspace(k_lo_ext, k_hi_ext, n)
    rows = []
    meta = meta[meta["slice_id"].isin(params)].copy()
    for (d, sym), g in meta.groupby(["trade_date", "symbol"], sort=False):
        g = g.sort_values("T")
        recs = g.to_dict("records")
        for i in range(len(recs) - 1):
            a, b = recs[i], recs[i + 1]
            p1, p2 = params[a["slice_id"]], params[b["slice_id"]]
            lo = max(float(a["k_min"]), float(b["k_min"]))
            hi = min(float(a["k_max"]), float(b["k_max"]))
            row = {
                "trade_date": d, "symbol": sym,
                "T_near": a["T"], "T_far": b["T"],
                "slice_near": a["slice_id"], "slice_far": b["slice_id"],
                "k_lo": lo, "k_hi": hi,
            }
            dw_ext = p2.w(ext) - p1.w(ext)
            row["min_dw_ext"] = float(np.min(dw_ext))
            if hi <= lo:
                row.update({"min_dw": np.nan, "argmin_k": np.nan,
                            "pass": True, "overlap": False})
            else:
                grid = np.linspace(lo, hi, n)
                dw = p2.w(grid) - p1.w(grid)
                j = int(np.argmin(dw))
                row.update({"min_dw": float(dw[j]), "argmin_k": float(grid[j]),
                            "pass": bool(dw[j] >= cfg.SVI_G_TOL), "overlap": True})
            rows.append(row)
    return pd.DataFrame(rows)
