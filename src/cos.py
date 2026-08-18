"""Fang-Oosterlee COS pricer, parameterised on the forward.

The density of z = ln(S_T/F) is expanded in a cosine series on a truncated
interval [a, b], and the option value becomes a dot product between the series
coefficients (from the characteristic function) and the payoff coefficients
(in closed form). Because the truncation is on z rather than on ln(S/K), the
interval and the characteristic-function evaluations do not depend on the
strike: one CF evaluation set per maturity prices the entire smile as a single
matrix product.

Deep out-of-the-money policy
----------------------------
This module always prices the PUT by COS and obtains calls by put-call parity,
C = P + D(F - K). The reason is conditioning. The call's payoff coefficients
involve chi_n(0, b), whose terms grow like e^b; a deep out-of-the-money call
worth 1e-6 of the forward is then computed as the near-cancellation of terms of
order F, and its relative error explodes. The put's integration domain is
[a, min(k,b)] with the upper end at or below zero, so every term is O(K) and the
sum is well scaled. Since implied volatilities are inverted from out-of-the-money
prices anyway, both wings end up computed from well-conditioned quantities.

The truncation width L is not taken on faith. Correctness is established by
re-pricing across L in {8, 10, 12, 16, 24} and confirming the price does not
move; an error in the cumulant formulas that size [a, b] would surface there
rather than pass silently.
"""

from __future__ import annotations

import numpy as np

from . import config as cfg
from .heston import HestonParams, cf_gbm, cf_heston, heston_cumulants


def _truncation(c1: float, c2: float, c4: float, L: float) -> tuple[float, float]:
    width = L * np.sqrt(abs(c2) + np.sqrt(abs(c4)))
    return c1 - width, c1 + width


def _chi_psi(a: float, b: float, d: np.ndarray, N: int):
    """Integrals of e^z cos(...) and cos(...) over [a, d], for every d at once.

    Returns (N, n_strikes) arrays. The lower limit is always a for a put, which
    simplifies the c-terms to constants. Fang-Oosterlee (22)-(23).
    """
    w = (np.arange(N) * np.pi / (b - a))[:, None]     # (N, 1)
    d = np.atleast_1d(d)[None, :]                     # (1, nK)
    dc = (d - a) * w
    ea, ed = np.exp(a), np.exp(d)

    chi = (1.0 / (1.0 + w ** 2)) * (
        np.cos(dc) * ed - ea + w * np.sin(dc) * ed
    )
    psi = np.empty_like(chi)
    psi[0, :] = (d - a).ravel()
    if N > 1:
        psi[1:, :] = np.sin(dc[1:, :]) / w[1:, :]
    return chi, psi


def cos_put(F, K, T: float, D: float, cf, c1: float, c2: float, c4: float = 0.0,
            N: int = cfg.COS_N, L: float = cfg.COS_L) -> np.ndarray:
    """COS price of a European put, vectorised over strikes.

    `cf` is a callable u -> characteristic function of z = ln(S_T/F). The
    truncation interval and the characteristic-function evaluations depend only
    on (T, params), never on the strike, so the whole smile is one matrix product
    against an (N, n_strikes) payoff-coefficient matrix.
    """
    K = np.atleast_1d(np.asarray(K, float))
    F = float(np.asarray(F, float).ravel()[0]) if np.ndim(F) else float(F)

    a, b = _truncation(c1, c2, c4, L)
    u = np.arange(N) * np.pi / (b - a)

    # Series coefficients of the density: computed once for the entire slice.
    A = np.real(cf(u) * np.exp(-1j * u * a))
    A[0] *= 0.5

    d = np.clip(np.log(K / F), a, b)
    chi, psi = _chi_psi(a, b, d, N)
    U = (2.0 / (b - a)) * (K[None, :] * psi - F * chi)
    V = D * (A @ U)
    return np.maximum(np.where(d > a, V, 0.0), 0.0)


def cos_price(F, K, T: float, D: float, cp, cf, c1: float, c2: float, c4: float = 0.0,
              N: int = cfg.COS_N, L: float = cfg.COS_L) -> np.ndarray:
    """Put by COS; call by put-call parity. See the module docstring."""
    K = np.atleast_1d(np.asarray(K, float))
    put = cos_put(F, K, T, D, cf, c1, c2, c4, N, L)
    cps = np.broadcast_to(np.asarray(cp), K.shape)
    is_call = np.array([str(c) in ("CE", "C", "1") for c in cps.ravel()]).reshape(K.shape)
    call = put + D * (float(F) - K)
    return np.where(is_call, np.maximum(call, 0.0), put)


def cos_price_heston(F, K, T: float, D: float, cp, p: HestonParams,
                     N: int = cfg.COS_N, L: float = cfg.COS_L) -> np.ndarray:
    c1, c2, c4 = heston_cumulants(T, p)
    return cos_price(F, K, T, D, cp, lambda u: cf_heston(u, T, p), c1, c2, c4, N, L)


def cos_price_gbm(F, K, T: float, D: float, cp, sigma: float,
                  N: int = cfg.COS_N, L: float = 10.0) -> np.ndarray:
    c1 = -0.5 * sigma ** 2 * T
    c2 = sigma ** 2 * T
    return cos_price(F, K, T, D, cp, lambda u: cf_gbm(u, T, sigma), c1, c2, 0.0, N, L)


def cos_convergence(F, K, T: float, D: float, p: HestonParams,
                    N_grid=cfg.COS_N_GRID, L_grid=cfg.COS_L_GRID):
    """Price across N and L; the reference is the largest N at the default L.

    This is what justifies the chosen (N, L) numerically instead of by citation.
    """
    import pandas as pd

    ref = cos_price_heston(F, K, T, D, "PE", p, N=max(N_grid) * 4, L=cfg.COS_L)
    rows = []
    for N in N_grid:
        v = cos_price_heston(F, K, T, D, "PE", p, N=N, L=cfg.COS_L)
        rows.append({"axis": "N", "value": N,
                     "max_abs_err": float(np.max(np.abs(v - ref))),
                     "max_err_of_F": float(np.max(np.abs(v - ref))) / float(F),
                     "max_rel_err": float(np.max(np.abs((v - ref) / np.maximum(ref, 1e-14))))})
    for L in L_grid:
        v = cos_price_heston(F, K, T, D, "PE", p, N=cfg.COS_N, L=L)
        rows.append({"axis": "L", "value": L,
                     "max_abs_err": float(np.max(np.abs(v - ref))),
                     "max_err_of_F": float(np.max(np.abs(v - ref))) / float(F),
                     "max_rel_err": float(np.max(np.abs((v - ref) / np.maximum(ref, 1e-14))))})
    return pd.DataFrame(rows)
