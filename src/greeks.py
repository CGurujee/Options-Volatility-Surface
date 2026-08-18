"""Greeks, closed form and by finite difference, with an honest agreement test.

Black-76 Greeks are analytic. Heston Greeks here are central finite differences
on the COS pricer, which is simple and obviously correct. (The analytic route --
differentiating the COS series term by term, where x enters only through
e^{i u_n x} so that delta and gamma cost one extra multiply on a vector already
in memory -- is the natural next step and is deliberately left out of this pass.)

Delta conventions
-----------------
Both are emitted, because they differ and the difference matters. Forward delta
is dV/dF = D*N(d1). Spot delta is dV/dS; since the forward here is estimated
from put-call parity rather than built from a dividend assumption, the consistent
chain rule is dF/dS = F/S, giving dV/dS = D*N(d1)*(F/S). No dividend yield ever
appears explicitly.

Testing a Greek against a finite difference
-------------------------------------------
A central difference cannot validate a formula where the Greek itself is
negligible. Measured on Black-76: at sigma=0.375, k=-0.53, T=0.05 the vega is
1.1e-8 against a price of 40.1, so the two bumped prices agree to sixteen
significant figures and their difference is pure rounding -- h=1e-4 reproduces
the closed form to five digits while h=1e-6 does not. The agreement check
therefore conditions on the magnitude of the Greek and reports the comparison
only where the finite difference is well posed. Reporting a "failure" there would
be measuring double precision, not the formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import bsm
from . import config as cfg
from .cos import cos_price_heston
from .heston import HestonParams

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def black76_greeks(F, K, T, sigma, D=1.0, cp="CE", S=None) -> dict:
    """Closed-form Black-76 Greeks. All broadcast over (strike x expiry)."""
    s = bsm.cp_to_sign(cp)
    F, K, T, sigma, D, s = np.broadcast_arrays(
        *(np.asarray(a, float) for a in (F, K, T, sigma, D, s)))
    d1, d2 = bsm.d1d2(F, K, T, sigma)
    sq = np.sqrt(np.maximum(T, 0.0))
    nd1 = _pdf(d1)

    fwd_delta = D * s * ndtr(s * d1)
    gamma_F = D * nd1 / np.maximum(F * sigma * sq, 1e-300)
    vega = D * F * nd1 * sq
    # Theta in FORWARD SPACE: the time derivative holding F and D fixed, which is
    # the decay of optionality alone,
    #     theta = -dV/dT |_{F,D}  =  -D F phi(d1) sigma / (2 sqrt(T)).
    # There is deliberately no r*V carry term. In this parameterisation r enters
    # only through D, so a carry term would double-count what rho already
    # measures, and it would not match a finite difference in T at fixed F and D
    # -- which is exactly how the agreement check bumps it. Adding one here
    # produced a 2.9% median discrepancy against the finite difference.
    theta = -D * F * nd1 * sigma / (2 * np.maximum(sq, 1e-300))
    rho = -T * D * s * (F * ndtr(s * d1) - K * ndtr(s * d2))
    vanna = vega / np.maximum(F, 1e-300) * (1 - d1 / np.maximum(sigma * sq, 1e-300))
    volga = vega * d1 * d2 / np.maximum(sigma, 1e-300)

    out = {"fwd_delta": fwd_delta, "gamma_F": gamma_F, "vega": vega,
           "theta": theta, "rho": rho, "vanna": vanna, "volga": volga}
    if S is not None:
        S = np.asarray(S, float)
        # dV/dS = dV/dF * dF/dS, and dF/dS = F/S when the forward is estimated
        # from parity rather than constructed from a dividend yield.
        out["spot_delta"] = fwd_delta * (F / np.maximum(S, 1e-300))
        out["spot_gamma"] = gamma_F * (F / np.maximum(S, 1e-300)) ** 2
    return out


def fd_greeks(pricer, base: dict, bumps: dict) -> dict:
    """Central finite differences of an arbitrary pricer.

    `pricer` takes the base dict with one key perturbed and returns a price array.
    """
    out = {}
    for name, h in bumps.items():
        up, dn = dict(base), dict(base)
        step = h * abs(base[name]) if name == "S" or name == "F" else h
        up[name] = base[name] + step
        dn[name] = base[name] - step
        out[name] = (pricer(up) - pricer(dn)) / (2 * step)
        out[name + "_h"] = step
    return out


def bsm_agreement(F=24000.0, D=0.985, n_k=21, Ts=(0.02, 0.08, 0.25),
                  sigmas=(0.10, 0.20, 0.40)) -> pd.DataFrame:
    """Closed-form vs central-difference Black-76 Greeks over a grid.

    Only cells where the Greek is large enough for a central difference to be
    well conditioned are compared; the count of excluded cells is reported so the
    exclusion is visible rather than silent.
    """
    rows = []
    for T in Ts:
        for sig in sigmas:
            K = F * np.exp(np.linspace(-0.25, 0.25, n_k))
            for cp in ("CE", "PE"):
                cf = black76_greeks(F, K, T, sig, D, cp)

                def price(F_=F, K_=K, T_=T, s_=sig, D_=D, cp_=cp):
                    return bsm.black76(F_, K_, T_, s_, D_, cp_)

                hF = 1e-4 * F
                d_fd = (price(F_=F + hF) - price(F_=F - hF)) / (2 * hF)
                g_fd = (price(F_=F + hF) - 2 * price() + price(F_=F - hF)) / hF ** 2
                hv = 1e-4
                v_fd = (price(s_=sig + hv) - price(s_=sig - hv)) / (2 * hv)
                hT = 1e-5
                t_fd = -(price(T_=T + hT) - price(T_=T - hT)) / (2 * hT)

                for name, an, fd, floor in (
                        ("delta", cf["fwd_delta"], d_fd, 1e-4),
                        ("gamma", cf["gamma_F"], g_fd, 1e-10),
                        ("vega", cf["vega"], v_fd, 1e-2),
                        ("theta", cf["theta"], t_fd, 1e-2)):
                    an = np.asarray(an, float)
                    ok = np.abs(an) > floor
                    if ok.sum() == 0:
                        continue
                    rel = np.abs(fd[ok] / an[ok] - 1.0)
                    rows.append({"greek": name, "T": T, "sigma": sig, "cp": cp,
                                 "n_compared": int(ok.sum()),
                                 "n_excluded": int((~ok).sum()),
                                 "max_rel_err": float(np.max(rel)),
                                 "median_rel_err": float(np.median(rel))})
    return pd.DataFrame(rows)


def heston_greeks_fd(F, K, T, D, cp, p: HestonParams,
                     hS: float = 1e-4, hv: float = 1e-6) -> pd.DataFrame:
    """Delta, gamma and dV/dv0 for Heston by central difference on the COS pricer.

    Spot is bumped through the forward: with the forward estimated from parity,
    a proportional move in S is a proportional move in F.
    """
    K = np.atleast_1d(np.asarray(K, float))
    F = float(F)
    h = hS * F

    v0 = cos_price_heston(F, K, T, D, cp, p)
    vp = cos_price_heston(F + h, K, T, D, cp, p)
    vm = cos_price_heston(F - h, K, T, D, cp, p)
    delta = (vp - vm) / (2 * h)
    gamma = (vp - 2 * v0 + vm) / h ** 2

    pu = HestonParams(p.v0 + hv, p.kappa, p.theta, p.xi, p.rho)
    pd_ = HestonParams(p.v0 - hv, p.kappa, p.theta, p.xi, p.rho)
    dv0 = (cos_price_heston(F, K, T, D, cp, pu)
           - cos_price_heston(F, K, T, D, cp, pd_)) / (2 * hv)

    return pd.DataFrame({"K": K, "price": v0, "delta": delta, "gamma": gamma,
                         "dV_dv0": dv0})


def heston_vs_bsm_delta(F, K, T, D, p: HestonParams) -> pd.DataFrame:
    """Heston delta beside the Black-76 delta at the same implied volatility.

    They differ because Heston's implied vol moves with spot; the gap is the
    smile's contribution to delta and is a useful sanity picture rather than a
    pass/fail test.
    """
    g = heston_greeks_fd(F, K, T, D, "PE", p)
    iv, st = bsm.implied_vol(g["price"].to_numpy(float), F, K, T, D, "PE", bound_eps=0.0)
    bs = black76_greeks(F, K, T, iv, D, "PE")
    g["iv"] = iv
    g["bsm_delta"] = bs["fwd_delta"]
    g["delta_gap"] = g["delta"] - g["bsm_delta"]
    return g
