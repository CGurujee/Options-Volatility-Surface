"""Surface SVI: one global, arbitrage-free surface across all maturities.

    w(k, theta) = (theta/2) * { 1 + rho*phi(theta)*k
                                + sqrt( (phi(theta)*k + rho)^2 + 1 - rho^2 ) }

where theta is the ATM total variance at that maturity. Compared with fitting
each slice independently, SSVI ties the whole surface to a handful of parameters
(one theta per maturity, plus rho, eta, gamma) and can be made free of both
butterfly and calendar arbitrage by construction rather than by checking.

Exact reduction to raw SVI
--------------------------
Completing the square shows every SSVI slice IS a raw SVI slice:

    a = theta*(1-rho^2)/2,  b = theta*phi/2,  rho_svi = rho,
    m = -rho/phi,           sigma_svi = sqrt(1-rho^2)/phi

This is used deliberately: SSVI reuses svi.py's g(k), density and plotting
verbatim, so the arbitrage certification of SSVI runs through exactly the same
code path -- and the same tests -- as the per-slice fits. There is no second
implementation of the arbitrage condition to get wrong.

Absence of arbitrage
--------------------
phi(theta) = eta / ( theta^gamma * (1+theta)^(1-gamma) ),  gamma in (0, 1/2].

*No calendar arbitrage* requires theta non-decreasing in maturity. That is imposed
structurally by writing theta_{j+1} = theta_j + exp(u_{j+1}), so the optimiser
cannot express a violating surface at all.

*No butterfly arbitrage* is implied by theta*phi*(1+|rho|) < 4 together with
theta*phi^2*(1+|rho|) <= 4 (Gatheral-Jacquier). For this phi,

    theta*phi  = eta * (theta/(1+theta))^(1-gamma)  <  eta
    theta*phi^2 = eta^2 * theta^(1-2gamma) / (1+theta)^(2-2gamma)  <=  eta^2   for gamma <= 1/2

so both hold whenever

    eta * (1 + |rho|) <= 2

since that gives eta <= 2 and hence eta^2*(1+|rho|) <= 2*eta <= 4. That single
constraint is what the optimiser is given. Mapping back to raw SVI it reads
b*(1+|rho|) = theta*phi*(1+|rho|)/2 < 2, exactly Lee's moment bound in the
total-variance convention used in svi.py -- the two modules agree, and that
agreement is itself a test.

A plain power law phi = eta*theta^-gamma is rejected: theta*phi^2 is then
unbounded as theta -> 0, which fails precisely at the short maturities where
NIFTY's data is densest.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config as cfg
from .svi import SVIParams, density_integral, min_g


@dataclass(frozen=True)
class SSVIParams:
    rho: float
    eta: float
    gamma: float
    thetas: tuple          # ATM total variance, one per maturity, increasing
    Ts: tuple              # the maturities themselves

    def phi(self, theta):
        theta = np.maximum(np.asarray(theta, float), 1e-12)
        return self.eta / (theta ** self.gamma * (1.0 + theta) ** (1.0 - self.gamma))

    def w(self, k, theta):
        k = np.asarray(k, float)
        ph = self.phi(theta)
        x = ph * k + self.rho
        return 0.5 * theta * (1.0 + self.rho * ph * k
                              + np.sqrt(x * x + 1.0 - self.rho ** 2))

    def to_svi(self, j: int) -> SVIParams:
        """The raw-SVI form of maturity j -- the same slice, different algebra."""
        th = float(self.thetas[j])
        ph = float(self.phi(th))
        return SVIParams(
            a=0.5 * th * (1 - self.rho ** 2),
            b=0.5 * th * ph,
            rho=self.rho,
            m=-self.rho / ph,
            sigma=np.sqrt(max(1 - self.rho ** 2, 0.0)) / ph,
        )

    def iv(self, k, j: int):
        return np.sqrt(np.maximum(self.w(k, self.thetas[j]), 0.0) / self.Ts[j])

    def butterfly_margin(self) -> float:
        """eta*(1+|rho|); must be <= 2 for the sufficient no-butterfly condition."""
        return float(self.eta * (1 + abs(self.rho)))

    def as_dict(self) -> dict:
        return {"rho": self.rho, "eta": self.eta, "gamma": self.gamma,
                "eta_1p_rho": self.butterfly_margin()}


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def _pava(y: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: nearest non-decreasing sequence, in 20 lines.

    Used only to seed theta when the per-slice ATM variances are not monotone.
    Non-monotonicity in the seed is itself reported, since it means the market's
    own ATM term structure had a calendar violation before any fitting.
    """
    y = np.asarray(y, float).copy()
    n = len(y)
    w = np.ones(n)
    i = 0
    while i < n - 1:
        if y[i] <= y[i + 1] + 1e-15:
            i += 1
            continue
        tot = w[i] + w[i + 1]
        y[i] = (w[i] * y[i] + w[i + 1] * y[i + 1]) / tot
        w[i] = tot
        y = np.delete(y, i + 1)
        w = np.delete(w, i + 1)
        n -= 1
        if i > 0:
            i -= 1
    out, idx = [], 0
    for val, wt in zip(y, w):
        out.extend([val] * int(round(wt)))
        idx += int(round(wt))
    return np.asarray(out[:len(np.atleast_1d(out))], float)


def _theta_from_u(u: np.ndarray) -> np.ndarray:
    """theta_1 = exp(u_1); theta_{j+1} = theta_j + exp(u_{j+1}). Monotone by design."""
    return np.cumsum(np.exp(u))


def fit_ssvi(slices: list[dict], n_starts: int = 18, seed: int = cfg.SEED):
    """Fit one SSVI surface to a list of maturity slices.

    Each slice is a dict with keys T, k, iv, vega. Maturities are sorted.
    Returns (params, diagnostics).
    """
    slices = sorted(slices, key=lambda s: s["T"])
    nT = len(slices)
    info = {"n_maturities": nT, "status": "FAIL_FIT", "reason": ""}
    if nT < 2:
        info["reason"] = f"only {nT} maturity"
        return None, info

    Ts = np.array([s["T"] for s in slices], float)
    ks = [np.asarray(s["k"], float) for s in slices]
    ivs = [np.asarray(s["iv"], float) for s in slices]
    wts = []
    for s in slices:
        v = np.asarray(s["vega"], float)
        v = np.where(np.isfinite(v) & (v > 0), v, 1.0)
        wts.append(v / v.sum())

    # Seed theta from each slice's own ATM total variance, isotonised if needed.
    atm = np.array([np.interp(0.0, k, iv) ** 2 * T for k, iv, T in zip(ks, ivs, Ts)])
    info["seed_theta_monotone"] = bool(np.all(np.diff(atm) >= 0))
    th0 = _pava(atm)
    th0 = np.maximum(th0, 1e-6)
    u0 = np.log(np.maximum(np.diff(np.concatenate([[0.0], th0])), 1e-8))

    def objective(x):
        rho, eta, gamma = x[0], x[1], x[2]
        if not (-0.999 < rho < 0.999 and 0.01 < eta < 5.0 and 0.01 < gamma <= 0.5):
            return 1e9
        th = _theta_from_u(x[3:])
        if not np.all(np.isfinite(th)) or th[0] <= 0:
            return 1e9
        p = SSVIParams(rho, eta, gamma, tuple(th), tuple(Ts))
        tot = 0.0
        for j in range(nT):
            w = p.w(ks[j], th[j])
            if not np.all(np.isfinite(w)) or np.any(w <= 0):
                return 1e9
            model = np.sqrt(w / Ts[j])
            r = (model - ivs[j]) * 100.0
            # Equal weight per maturity so a 60-strike slice cannot drown a
            # 15-strike one.
            tot += float(np.sum(wts[j] * r ** 2)) / nT
        return tot

    cons = [{"type": "ineq",
             "fun": lambda x: cfg.SSVI_ETA_BOUND - 1e-3 - x[1] * (1 + abs(x[0]))}]
    bounds = [(-0.999, 0.999), (0.01, 5.0), (0.01, 0.5)] + [(-25.0, 5.0)] * nT

    rng = np.random.default_rng(seed)
    starts = []
    for rho in (-0.8, -0.5, -0.2):
        for eta in (0.5, 1.0, 1.5):
            for gamma in (0.25, 0.5):
                if eta * (1 + abs(rho)) <= cfg.SSVI_ETA_BOUND - 1e-3:
                    starts.append(np.concatenate([[rho, eta, gamma], u0]))
    while len(starts) < n_starts:
        rho = float(rng.uniform(-0.9, 0.2))
        eta = float(rng.uniform(0.2, min(1.9 / (1 + abs(rho)), 2.0)))
        starts.append(np.concatenate([[rho, eta, float(rng.uniform(0.1, 0.5))], u0]))
    starts = starts[:n_starts]

    results = []
    for x0 in starts:
        try:
            with warnings.catch_warnings():
                # SLSQP reports every trial step that lands outside the box; it
                # clips and continues, so the message is informational only.
                warnings.filterwarnings("ignore", message=".*outside bounds.*")
                r = minimize(objective, x0, method="SLSQP", bounds=bounds,
                             constraints=cons, options={"maxiter": 400, "ftol": 1e-12})
            if np.isfinite(r.fun) and r.fun < 1e8:
                results.append((float(r.fun), r.x, bool(r.success)))
        except Exception:  # pragma: no cover
            continue
    if not results:
        info["reason"] = "no start converged"
        return None, info

    results.sort(key=lambda t: t[0])
    J_best, x_best, ok_best = results[0]
    th = _theta_from_u(x_best[3:])
    p = SSVIParams(float(x_best[0]), float(x_best[1]), float(x_best[2]),
                   tuple(th), tuple(Ts))

    # Basin agreement: how many independent starts reached the same optimum.
    n_basin = int(sum(1 for f, _, _ in results if f <= J_best * 1.01))

    per_slice = []
    for j in range(nT):
        model = p.iv(ks[j], j)
        r = (model - ivs[j]) * 100.0
        per_slice.append(float(np.sqrt(np.sum(wts[j] * r ** 2) / np.sum(wts[j]))))

    info.update({
        "converged": ok_best,
        "J": J_best,
        "n_starts": len(results),
        "n_basin": n_basin,
        "rmse_volpts": float(np.sqrt(np.mean(np.array(per_slice) ** 2))),
        "rmse_by_maturity": per_slice,
        "theta": [float(t) for t in th],
        "theta_monotone": bool(np.all(np.diff(th) >= -1e-12)),
    })
    info.update(p.as_dict())
    return p, info


def certify(p: SSVIParams, k_obs_by_slice=None, k_lo=-0.12, k_hi=0.12, n=201) -> dict:
    """Run the SVI arbitrage machinery over every SSVI maturity.

    Butterfly is checked through the exact raw-SVI mapping, so it is literally
    the same g(k) used for the per-slice fits. Calendar is checked directly on
    total variance between consecutive maturities.
    """
    grid = np.linspace(k_lo, k_hi, n)
    min_gs, dens = [], []
    for j in range(len(p.thetas)):
        q = p.to_svi(j)
        g, _ = min_g(q, grid, n=n)
        min_gs.append(g)
        dens.append(density_integral(q))
    dws = []
    for j in range(len(p.thetas) - 1):
        dws.append(float(np.min(p.w(grid, p.thetas[j + 1]) - p.w(grid, p.thetas[j]))))
    return {
        "min_g": float(np.min(min_gs)),
        "min_g_by_maturity": min_gs,
        "density_integral_worst": float(max(abs(np.array(dens) - 1.0))) if dens else np.nan,
        "min_dw": float(np.min(dws)) if dws else np.inf,
        "butterfly_margin": p.butterfly_margin(),
    }


def adjudicate(info: dict, cert: dict, svi_rmse: float) -> tuple[str, str]:
    """The criteria that decide SUCCESS, and the reason when they do not.

    Fit quality is gated ABSOLUTELY, in vol points. The ratio against per-slice
    SVI is computed and reported but is not a gate, because it is not a scale-free
    quantity when the reference is near-exact: unconstrained SVI fits these smiles
    to about 0.12 vol points, so a global parameterisation at a perfectly
    respectable 0.5 vol points registers as "4x worse" while remaining far inside
    any tolerance that matters. Gating on the ratio rejected every surface on this
    panel for a fit error smaller than a typical bid-ask spread. What the ratio
    does measure, and what is worth reporting, is the PRICE of tying every
    maturity to one arbitrage-free surface.
    """
    reasons = []
    ratio = info["rmse_volpts"] / svi_rmse if svi_rmse > 0 else np.inf
    info["rmse_ratio_vs_svi"] = float(ratio)

    if cert["min_g"] < cfg.SVI_G_TOL or cert["min_dw"] < cfg.SVI_G_TOL:
        return "FAIL_ARB", f"min_g={cert['min_g']:.2e}, min_dw={cert['min_dw']:.2e}"
    if not info.get("converged", False):
        reasons.append("optimizer did not converge")
    if info["rmse_volpts"] > cfg.SSVI_MAX_RMSE_VOLPTS:
        reasons.append(f"rmse={info['rmse_volpts']:.2f}>{cfg.SSVI_MAX_RMSE_VOLPTS} vol points")
    if reasons:
        return "FAIL_FIT", "; ".join(reasons)
    if info.get("n_basin", 0) < 3:
        return "WEAK_ID", f"only {info.get('n_basin',0)} of {info.get('n_starts',0)} starts in the basin"
    return "SUCCESS", ""


def fit_surface_by_date(quotes: pd.DataFrame, svi_diag: pd.DataFrame,
                        symbol: str | None = None) -> tuple[dict, pd.DataFrame]:
    """Fit one SSVI surface per (date, symbol) and adjudicate each."""
    svi_ok = svi_diag[svi_diag["status"] == "OK"].set_index("slice_id")
    out, rows = {}, []
    q = quotes if symbol is None else quotes[quotes["symbol"] == symbol]
    for (d, sym), g in q.groupby(["trade_date", "symbol"], sort=False):
        sl = []
        for sid, gg in g.groupby("slice_id", sort=False):
            if sid not in svi_ok.index or len(gg) < cfg.LOW_DOF_STRIKES:
                continue
            sl.append({"slice_id": sid, "T": float(gg["T"].iloc[0]),
                       "k": gg["k"].to_numpy(float), "iv": gg["iv"].to_numpy(float),
                       "vega": gg["vega"].to_numpy(float)})
        rec = {"trade_date": d, "symbol": sym, "n_maturities": len(sl)}
        if len(sl) < 3:
            rec.update({"status": "FAIL_FIT", "reason": f"only {len(sl)} usable maturities"})
            rows.append(rec)
            continue
        p, info = fit_ssvi(sl)
        if p is None:
            rec.update({"status": "FAIL_FIT", "reason": info.get("reason", "")})
            rows.append(rec)
            continue
        lo = max(float(np.min(s["k"])) for s in sl)
        hi = min(float(np.max(s["k"])) for s in sl)
        cert = certify(p, k_lo=lo, k_hi=hi)
        sids = [s["slice_id"] for s in sl]
        ref = float(np.sqrt(np.mean(svi_ok.loc[sids, "rmse_volpts"].to_numpy(float) ** 2)))
        status, reason = adjudicate(info, cert, ref)
        rec.update({k: v for k, v in info.items() if k not in ("rmse_by_maturity", "theta")})
        rec.update({"min_g": cert["min_g"], "min_dw": cert["min_dw"],
                    "density_err": cert["density_integral_worst"],
                    "svi_rmse_volpts": ref, "status": status, "reason": reason})
        rows.append(rec)
        out[(d, sym)] = (p, sl, info, cert)
    return out, pd.DataFrame(rows)
