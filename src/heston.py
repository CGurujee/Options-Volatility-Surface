"""Heston characteristic function and an independent quadrature pricer.

Model, under the forward measure and written on z = ln(S_T / F_T):

    dv = kappa (theta - v) dt + xi sqrt(v) dW_v
    dz = -v/2 dt + sqrt(v) dW_s,      d<W_s, W_v> = rho dt

Working on z rather than ln(S) removes the drift entirely, which has a useful
side effect: phi(0) = 1 and phi(-i) = 1 both become free correctness tests, the
second being exactly the martingale property E[S_T] = F.

The "little Heston trap"
------------------------
The characteristic function involves log((1 - g e^{-d tau})/(1 - g)). Written with

    g1 = (kappa - rho xi i u + d) / (kappa - rho xi i u - d)

and e^{+d tau}, the argument of the logarithm crosses the branch cut of the
principal log for large tau or large xi, and the CF becomes discontinuous in u --
prices then jump for no economic reason. Using the reciprocal root

    g2 = (kappa - rho xi i u - d) / (kappa - rho xi i u + d)

with e^{-d tau} keeps |g2 e^{-d tau}| < 1, so the argument stays in the right
half-plane and the principal branch is correct everywhere (Albrecher, Mayer,
Schoutens, Tistaert 2007). This implementation uses the g2 form. The failure is
invisible on this data set, where T <= 0.25, but it is a genuine correctness
issue and the fix costs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad


@dataclass(frozen=True)
class HestonParams:
    v0: float       # initial variance
    kappa: float    # mean-reversion speed
    theta: float    # long-run variance
    xi: float       # vol of vol
    rho: float      # spot/vol correlation

    def feller(self) -> float:
        """2*kappa*theta / xi^2. Below 1 the variance process can touch zero."""
        return 2.0 * self.kappa * self.theta / max(self.xi ** 2, 1e-300)

    def as_dict(self) -> dict:
        return {"v0": self.v0, "kappa": self.kappa, "theta": self.theta,
                "xi": self.xi, "rho": self.rho, "feller": self.feller()}


#: Vol-of-vol to use when testing that Heston degenerates to Black-76.
#: The CF carries xi^2 in the denominators of both C and D, so the limit xi -> 0
#: is a 0/0 form numerically. Measured error against Black-76 at
#: v0 = theta = 0.04, kappa = 1, rho = 0, T = 0.25 is V-shaped in xi:
#:
#:      xi     1e-1     1e-2     1e-3     1e-4     1e-6     1e-8
#:   dIV     2.2e-1   2.3e-3   2.3e-5   7.6e-7   2.1e-2   7.7e+0   (vol points)
#:
#: The model error falls as O(xi^2) while the floating-point error grows as
#: O(1/xi^2); 1e-4 sits at the crossover. Testing the limit at 1e-8 measures
#: double precision, not the characteristic function.
XI_DEGENERATE = 1e-4


def cf_heston(u, T: float, p: HestonParams, trap: bool = True) -> np.ndarray:
    """Characteristic function of z = ln(S_T/F_T). Vectorised in u.

    `trap=False` selects the naive g1 branch deliberately, so the regression test
    can demonstrate that the branch-continuity check actually detects the bug
    rather than merely passing.
    """
    u = np.asarray(u, dtype=complex)
    kappa, theta, xi, rho, v0 = p.kappa, p.theta, p.xi, p.rho, p.v0

    beta = kappa - rho * xi * 1j * u
    d = np.sqrt(beta ** 2 + xi ** 2 * (1j * u + u ** 2))

    if trap:
        g = (beta - d) / (beta + d)
        e = np.exp(-d * T)
        C = (kappa * theta / xi ** 2) * ((beta - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
        D = ((beta - d) / xi ** 2) * (1 - e) / (1 - g * e)
    else:
        g = (beta + d) / (beta - d)
        e = np.exp(d * T)
        C = (kappa * theta / xi ** 2) * ((beta + d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
        D = ((beta + d) / xi ** 2) * (1 - e) / (1 - g * e)

    return np.exp(C + D * v0)


def cf_gbm(u, T: float, sigma: float) -> np.ndarray:
    """Characteristic function of z = ln(S_T/F) under Black-76. Same convention."""
    u = np.asarray(u, dtype=complex)
    return np.exp(-0.5 * 1j * u * sigma ** 2 * T - 0.5 * u ** 2 * sigma ** 2 * T)


def heston_cumulants(T: float, p: HestonParams) -> tuple[float, float, float]:
    """First and second cumulants of z, used only to size the COS truncation.

    Correctness of the pricer does not rest on these being right: the truncation
    width L is validated empirically by re-pricing across a range of L and
    checking the answer does not move (see cos.cos_convergence). An error here
    would show up there rather than passing silently.
    """
    kappa, theta, xi, rho, v0 = p.kappa, p.theta, p.xi, p.rho, p.v0
    e = np.exp(-kappa * T)
    c1 = (1 - e) * (theta - v0) / (2 * kappa) - 0.5 * theta * T
    c2 = (1.0 / (8.0 * kappa ** 3)) * (
        xi * T * kappa * e * (v0 - theta) * (8 * kappa * rho - 4 * xi)
        + kappa * rho * xi * (1 - e) * (16 * theta - 8 * v0)
        + 2 * theta * kappa * T * (-4 * kappa * rho * xi + xi ** 2 + 4 * kappa ** 2)
        + xi ** 2 * ((theta - 2 * v0) * np.exp(-2 * kappa * T) + theta * (6 * e - 7) + 2 * v0)
        + 8 * kappa ** 2 * (v0 - theta) * (1 - e)
    )
    return float(c1), float(abs(c2)), 0.0


def heston_price_quad(F, K, T: float, D: float, cp, p: HestonParams,
                      limit: int = 400) -> np.ndarray:
    """Lewis (2000) single-integral price -- an independent check on COS.

        C = D * [ F - (sqrt(F K)/pi) * Int_0^inf Re( e^{i u X} phi(u - i/2) ) du/(u^2+1/4) ]

    with X = ln(F/K). This is adaptive quadrature of a different integrand from a
    different derivation, so agreement with the COS pricer is genuine evidence
    rather than two implementations of the same formula agreeing with each other.
    It is also accurate deep out of the money, where COS is most delicate.
    """
    F = np.atleast_1d(np.asarray(F, float))
    K = np.atleast_1d(np.asarray(K, float))
    F, K = np.broadcast_arrays(F, K)
    cps = np.broadcast_to(np.asarray(cp), F.shape)
    out = np.empty(F.shape, float)

    for idx in np.ndindex(F.shape):
        f, k = float(F[idx]), float(K[idx])
        X = np.log(f / k)

        def integrand(u, X=X):
            phi = cf_heston(np.array([u - 0.5j]), T, p)[0]
            return float(np.real(np.exp(1j * u * X) * phi) / (u * u + 0.25))

        val, _ = quad(integrand, 0.0, np.inf, limit=limit, epsabs=1e-13, epsrel=1e-13)
        call = D * (f - np.sqrt(f * k) / np.pi * val)
        s = str(cps[idx])
        out[idx] = call if s in ("CE", "C", "1") else call - D * (f - k)
    return out


def martingale_error(T: float, p: HestonParams) -> float:
    """|phi(-i) - 1|. Zero for a correctly normalised CF, since phi(-i) = E[S_T]/F."""
    return float(abs(cf_heston(np.array([-1j]), T, p)[0] - 1.0))


def branch_continuity(T: float, p: HestonParams, u_max: float = 200.0,
                      n: int = 20000, trap: bool = True) -> float:
    """Largest jump in arg(phi) between adjacent u. Detects the branch-cut bug.

    A continuous characteristic function has a small maximum increment on a fine
    grid. The naive g1 form does not, for large T and xi.
    """
    u = np.linspace(1e-6, u_max, n)
    ph = cf_heston(u, T, p, trap=trap)
    ang = np.unwrap(np.angle(ph))
    return float(np.max(np.abs(np.diff(ang))))
