"""Black-76 pricing on the forward, and implied-volatility inversion.

Everything is parameterised on the forward F rather than spot S. That is the
choice that decouples the surface from the interest rate: the option value in
forward terms, c = C/D = F*N(d1) - K*N(d2), does not contain r at all. The rate
enters only through the discount factor D, which multiplies the whole price. On
NSE EOD settlement data the rate is not identifiable from put-call parity (see
forwards.py), so pushing it into a single multiplicative factor is what makes
the surface robust to not knowing it.

Vectorised throughout; scipy.special.ndtr rather than scipy.stats.norm.cdf,
which is roughly two orders of magnitude faster over a strike x expiry grid.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from . import config as cfg

SQRT_2PI = np.sqrt(2.0 * np.pi)

# Inversion status codes, reported as a histogram at Gate 1 so that "we inverted
# N quotes" is never an unqualified claim.
IV_OK_NEWTON = 0
IV_OK_BRENT = 1
IV_OUT_OF_BOUNDS = 2
IV_NO_CONVERGE = 3
IV_BAD_INPUT = 4
IV_NOT_IDENTIFIABLE = 5

# Convergence is judged in sigma space, not price space: we want the volatility
# to a tolerance, and |dPrice| / vega is exactly the implied error in sigma. An
# absolute price tolerance is not equivalent -- for a deep-OTM option worth 1e-20
# a wide band of volatilities produces the same double, so an absolute test
# "converges" on a meaningless answer. Where vega is below IV_VEGA_FLOOR (scaled
# by D*F) the price simply does not pin sigma down, and we say so rather than
# returning a number.
IV_SIGMA_TOL = 1e-8
IV_VEGA_FLOOR = 1e-10

CP_SIGN = {"CE": 1.0, "PE": -1.0, "C": 1.0, "P": -1.0, 1: 1.0, -1: -1.0}


def cp_to_sign(cp) -> np.ndarray:
    """Map {'CE','PE'} (or +/-1) to +/-1.0, broadcasting over arrays."""
    arr = np.asarray(cp)
    if arr.dtype.kind in "if":
        return np.sign(arr).astype(float)
    return np.vectorize(lambda x: CP_SIGN[x], otypes=[float])(arr)


def _norm_pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def d1d2(F, K, T, sigma):
    """Black-76 d1, d2 expressed through total variance w = sigma^2 T.

    Writing d1 = (-k + w/2)/sqrt(w) with k = log(K/F) keeps the algebra in the
    same coordinates the SVI surface uses, so there is one moneyness convention
    in the whole project.
    """
    F, K, T, sigma = np.broadcast_arrays(
        np.asarray(F, float), np.asarray(K, float), np.asarray(T, float), np.asarray(sigma, float)
    )
    w = np.maximum(sigma * sigma * T, 0.0)
    sw = np.sqrt(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.log(K / F)
        d1 = np.where(sw > 0, (-k + 0.5 * w) / sw, np.inf * np.sign(-k))
        d2 = d1 - sw
    return d1, d2


def black76(F, K, T, sigma, D=1.0, cp="CE"):
    """Undiscounted-forward Black-76 price, multiplied by the discount factor D."""
    s = cp_to_sign(cp)
    F, K, T, sigma, D, s = np.broadcast_arrays(
        np.asarray(F, float), np.asarray(K, float), np.asarray(T, float),
        np.asarray(sigma, float), np.asarray(D, float), s,
    )
    d1, d2 = d1d2(F, K, T, sigma)
    px = D * s * (F * ndtr(s * d1) - K * ndtr(s * d2))
    intrinsic = D * np.maximum(s * (F - K), 0.0)
    degenerate = (sigma <= 0) | (T <= 0)
    return np.where(degenerate, intrinsic, px)


def vega(F, K, T, sigma, D=1.0):
    """dPrice/dsigma, per unit of vol (not per vol point). Same for call and put.

    Note for the finite-difference agreement check: a central difference on the
    price cannot validate this formula where vega itself is negligible. At
    sigma=0.375, k=-0.53, T=0.05 the vega is 1.1e-8 against a price of 40.1, so
    the two bumped prices agree to 16 significant figures and the difference is
    pure rounding. Verified behaviour there: h=1e-4 reproduces the closed form to
    five digits, h=1e-6 does not. The Gate-4 check must therefore condition on
    the Greek's magnitude and use a step matched to it, or it reports a failure
    that is an artifact of the test rather than the formula.
    """
    F, K, T, sigma, D = np.broadcast_arrays(
        np.asarray(F, float), np.asarray(K, float), np.asarray(T, float),
        np.asarray(sigma, float), np.asarray(D, float),
    )
    d1, _ = d1d2(F, K, T, sigma)
    v = D * F * _norm_pdf(d1) * np.sqrt(np.maximum(T, 0.0))
    return np.where((sigma > 0) & (T > 0), v, 0.0)


def arb_bounds(F, K, T, D=1.0, cp="CE"):
    """No-arbitrage bounds on the discounted price.

    A call must sit in (D*max(F-K,0), D*F); a put in (D*max(K-F,0), D*K). Quotes
    outside these cannot be inverted at any volatility, so they are counted and
    reported rather than silently dropped.
    """
    s = cp_to_sign(cp)
    F, K, D, s = np.broadcast_arrays(
        np.asarray(F, float), np.asarray(K, float), np.asarray(D, float), s
    )
    lo = D * np.maximum(s * (F - K), 0.0)
    hi = np.where(s > 0, D * F, D * K)
    return lo, hi


def implied_vol(price, F, K, T, D=1.0, cp="CE",
                lo=cfg.IV_LO, hi=cfg.IV_HI, tol=cfg.IV_TOL,
                max_newton=cfg.IV_MAX_NEWTON, bound_eps=cfg.ARB_BOUND_EPS):
    """Invert Black-76 for sigma. Returns (sigma, status).

    Vectorised Newton from a Brenner-Subrahmanyam seed, with a maintained
    bracket so an iterate can never leave (lo, hi); elements that have not
    converged fall back to scalar Brent on the same bracket. Returning a status
    array rather than raising means one bad quote cannot kill a whole slice --
    which matters, because on this data a handful of stale wing marks per slice
    is normal.

    `bound_eps` is an absolute price tolerance on the no-arbitrage bounds, sized
    for NIFTY-scale market quotes. Synthetic round-trip tests, whose prices can
    legitimately be far smaller than one rupee, should pass bound_eps=0.
    """
    price, F, K, T, D = np.broadcast_arrays(
        np.asarray(price, float), np.asarray(F, float), np.asarray(K, float),
        np.asarray(T, float), np.asarray(D, float),
    )
    s = np.broadcast_to(cp_to_sign(cp), price.shape)
    shape = price.shape
    price, F, K, T, D, s = (np.ravel(a).astype(float).copy() for a in (price, F, K, T, D, s))

    sigma = np.full(price.shape, np.nan)
    status = np.full(price.shape, IV_BAD_INPUT, dtype=np.int8)

    good = np.isfinite(price) & (F > 0) & (K > 0) & (T > 0) & (D > 0)
    b_lo, b_hi = arb_bounds(F, K, T, D, np.where(s > 0, "CE", "PE"))
    inside = good & (price > b_lo + bound_eps) & (price < b_hi - bound_eps)
    status[good & ~inside] = IV_OUT_OF_BOUNDS

    idx = np.flatnonzero(inside)
    if idx.size == 0:
        return sigma.reshape(shape), status.reshape(shape)

    p, f, k, t, d, sg = price[idx], F[idx], K[idx], T[idx], D[idx], s[idx]

    # Brenner-Subrahmanyam: for an ATM option c ~ 0.4 * F * sigma * sqrt(T).
    # Away from the money it is only a seed, but a good one.
    x = np.clip((p / d) / f, 1e-12, 0.99)
    seed = np.clip(x * SQRT_2PI / np.sqrt(np.maximum(t, 1e-12)), lo * 10, hi * 0.5)

    a = np.full(idx.size, lo)
    b = np.full(idx.size, hi)
    v = seed.copy()

    for _ in range(max_newton):
        px = black76(f, k, t, v, d, np.where(sg > 0, "CE", "PE"))
        diff = px - p
        # Maintain the bracket: price is increasing in sigma.
        a = np.where(diff < 0, np.maximum(a, v), a)
        b = np.where(diff > 0, np.minimum(b, v), b)
        if np.all(np.abs(diff) < tol):
            break
        vg = vega(f, k, t, v, d)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = np.where(vg > 1e-12, diff / vg, 0.0)
        v_new = v - step
        # Fall back to bisection wherever Newton would leave the bracket or vega
        # has collapsed (deep in or out of the money).
        bad = ~np.isfinite(v_new) | (v_new <= a) | (v_new >= b) | (vg <= 1e-12)
        v = np.where(bad, 0.5 * (a + b), v_new)

    def sigma_error(vv):
        """Price residual expressed as an error in sigma."""
        pxx = black76(f, k, t, vv, d, np.where(sg > 0, "CE", "PE"))
        vg = vega(f, k, t, vv, d)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.where(vg > 0, np.abs(pxx - p) / vg, np.inf), vg

    err, vg = sigma_error(v)
    conv = err < IV_SIGMA_TOL
    sub_status = np.where(conv, IV_OK_NEWTON, IV_NO_CONVERGE).astype(np.int8)

    # Scalar Brent on the maintained bracket for the stragglers.
    for j in np.flatnonzero(~conv):
        cpj = "CE" if sg[j] > 0 else "PE"
        try:
            v[j] = brentq(
                lambda z: float(black76(f[j], k[j], t[j], z, d[j], cpj)) - p[j],
                lo, hi, xtol=1e-14, rtol=8.9e-16, maxiter=200,
            )
            sub_status[j] = IV_OK_BRENT
        except (ValueError, RuntimeError):
            sub_status[j] = IV_NO_CONVERGE

    # Final adjudication, applied to every element rather than only the failures.
    # Matching the price is not sufficient: where vega is below the floor, a band
    # of volatilities maps to the same representable price, so a root-finder can
    # report success on a sigma that is materially wrong. Identifiability is a
    # property of the quote, not of whether the solver terminated.
    err, vg = sigma_error(v)
    unidentifiable = vg < IV_VEGA_FLOOR * d * f
    failed = (err >= IV_SIGMA_TOL) & ~unidentifiable
    sub_status = np.where(unidentifiable, IV_NOT_IDENTIFIABLE,
                          np.where(failed, IV_NO_CONVERGE, sub_status)).astype(np.int8)
    v = np.where(unidentifiable, np.nan, v)

    sigma[idx] = v
    status[idx] = sub_status
    return sigma.reshape(shape), status.reshape(shape)


def total_variance(sigma, T):
    return np.asarray(sigma, float) ** 2 * np.asarray(T, float)


def iv_from_w(w, T):
    return np.sqrt(np.maximum(np.asarray(w, float), 0.0) / np.asarray(T, float))


def status_histogram(status) -> dict:
    names = {
        IV_OK_NEWTON: "newton", IV_OK_BRENT: "brent", IV_OUT_OF_BOUNDS: "out_of_bounds",
        IV_NO_CONVERGE: "no_converge", IV_BAD_INPUT: "bad_input",
        IV_NOT_IDENTIFIABLE: "not_identifiable",
    }
    vals, counts = np.unique(np.asarray(status), return_counts=True)
    return {names.get(int(v), str(v)): int(c) for v, c in zip(vals, counts)}
