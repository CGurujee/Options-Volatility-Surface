"""Assemble fitted slices into a surface and certify the assembled object.

Maturity interpolation is linear in TOTAL VARIANCE at fixed log-moneyness, not
linear in volatility. The reason is structural rather than aesthetic: if two
neighbouring slices satisfy the calendar condition w(k,T2) >= w(k,T1), then any
convex combination of them in w is automatically monotone in T as well, so
interpolation cannot manufacture a calendar arbitrage between fitted maturities.
Interpolating volatility linearly has no such guarantee.

Beyond the longest fitted maturity we extrapolate at flat forward variance,
w(k,T) = w(k,T_N) * T/T_N, and below the shortest likewise. Every extrapolated
value is flagged, and the arbitrage scan covers the interpolated grid too -- the
object being certified is the surface, not just the slices it was built from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg
from .svi import SVIParams, density_integral, min_g


@dataclass
class Surface:
    kind: str                      # 'ssvi' | 'svi'
    slices: dict                   # T -> SVIParams
    forwards: pd.DataFrame         # one row per maturity: T, F, D, expiry
    meta: dict = field(default_factory=dict)

    @property
    def Ts(self) -> np.ndarray:
        return np.array(sorted(self.slices), float)

    def w(self, k, T):
        """Total variance at (k, T), interpolated linearly in w."""
        k = np.asarray(k, float)
        Ts = self.Ts
        T = float(T)
        if T <= Ts[0]:
            return self.slices[Ts[0]].w(k) * (T / Ts[0])
        if T >= Ts[-1]:
            return self.slices[Ts[-1]].w(k) * (T / Ts[-1])
        j = int(np.searchsorted(Ts, T)) - 1
        T1, T2 = Ts[j], Ts[j + 1]
        w1, w2 = self.slices[T1].w(k), self.slices[T2].w(k)
        lam = (T - T1) / (T2 - T1)
        return (1 - lam) * w1 + lam * w2

    def iv(self, k, T):
        return np.sqrt(np.maximum(self.w(k, T), 0.0) / float(T))

    def is_extrapolated(self, T) -> bool:
        Ts = self.Ts
        return bool(T < Ts[0] or T > Ts[-1])

    def grid(self, kgrid, Tgrid) -> pd.DataFrame:
        rows = []
        for T in Tgrid:
            iv = self.iv(kgrid, T)
            for kk, vv in zip(np.atleast_1d(kgrid), np.atleast_1d(iv)):
                rows.append({"k": float(kk), "T": float(T), "iv": float(vv),
                             "extrapolated": self.is_extrapolated(T)})
        return pd.DataFrame(rows)


def build_surface(slice_params: dict, forwards: pd.DataFrame, kind: str,
                  k_ranges: dict | None = None) -> Surface:
    """slice_params maps slice_id -> SVIParams; forwards supplies T per slice.

    `k_ranges` maps slice_id -> (k_min, k_max) observed in the data. It is stored
    so the arbitrage scan can confine itself to the region every slice actually
    covers, rather than comparing extrapolations.
    """
    fw = forwards.set_index("slice_id")
    by_T = {}
    rows = []
    lo, hi = -np.inf, np.inf
    for sid, p in slice_params.items():
        if sid not in fw.index:
            continue
        rec = fw.loc[sid]
        by_T[float(rec["T"])] = p
        rows.append({"slice_id": sid, "T": float(rec["T"]), "F": float(rec["F"]),
                     "D": float(rec["D"]), "expiry": rec["expiry"]})
        if k_ranges and sid in k_ranges:
            lo = max(lo, float(k_ranges[sid][0]))
            hi = min(hi, float(k_ranges[sid][1]))
    meta = {}
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        meta["k_lo"], meta["k_hi"] = lo, hi
    return Surface(kind=kind, slices=by_T,
                   forwards=pd.DataFrame(rows).sort_values("T").reset_index(drop=True),
                   meta=meta)


def arb_scan(surf: Surface, k_lo=None, k_hi=None, nk=201, nT=40) -> dict:
    """Re-certify the assembled surface, including interpolated maturities.

    Butterfly is evaluated on the fitted slices (where an exact SVI form exists);
    calendar is evaluated on a dense maturity grid spanning the fitted range, so
    it covers the interpolation, not only the nodes.

    The moneyness window defaults to the range every slice in the surface
    actually covers. Widening it past the data compares one fitted curve against
    another's extrapolation, which crosses for reasons that have nothing to do
    with arbitrage in the market.
    """
    k_lo = surf.meta.get("k_lo", -0.10) if k_lo is None else k_lo
    k_hi = surf.meta.get("k_hi", 0.10) if k_hi is None else k_hi
    k = np.linspace(k_lo, k_hi, nk)
    Ts = surf.Ts
    if len(Ts) == 0:
        return {"min_g": np.nan, "min_dw": np.nan, "n_maturities": 0}

    gs = [min_g(surf.slices[T], k)[0] for T in Ts]
    dens = [density_integral(surf.slices[T]) for T in Ts]

    grid_T = np.linspace(Ts[0], Ts[-1], nT) if len(Ts) > 1 else Ts
    W = np.array([surf.w(k, T) for T in grid_T])
    dW = np.diff(W, axis=0)
    return {
        "n_maturities": len(Ts),
        "k_lo": float(k_lo), "k_hi": float(k_hi),
        "min_g": float(np.min(gs)),
        "worst_density_err": float(np.max(np.abs(np.array(dens) - 1.0))),
        "min_dw_fitted": float(np.min([np.min(surf.slices[Ts[i + 1]].w(k) - surf.slices[Ts[i]].w(k))
                                       for i in range(len(Ts) - 1)])) if len(Ts) > 1 else np.inf,
        "min_dw_interpolated": float(np.min(dW)) if dW.size else np.inf,
    }


def residual_buckets(quotes: pd.DataFrame, params: dict, forwards: pd.DataFrame) -> pd.DataFrame:
    """Model-minus-market implied vol, bucketed by moneyness and tenor.

    Bias is reported alongside RMSE and matters more: a signed pattern across
    moneyness is model misspecification, whereas symmetric scatter is noise.
    """
    fw = forwards.set_index("slice_id")
    rows = []
    for sid, g in quotes.groupby("slice_id", sort=False):
        if sid not in params or sid not in fw.index:
            continue
        T = float(fw.loc[sid, "T"])
        model = params[sid].iv(g["k"].to_numpy(float), T)
        rows.append(pd.DataFrame({
            "symbol": g["symbol"].values, "dte": g["dte"].values,
            "k": g["k"].values, "resid": (model - g["iv"].to_numpy(float)) * 100,
        }))
    if not rows:
        return pd.DataFrame()
    r = pd.concat(rows, ignore_index=True)
    r["mny"] = pd.cut(r["k"], list(cfg.MONEYNESS_BUCKETS))
    r["tenor"] = pd.cut(r["dte"], list(cfg.TENOR_BUCKETS),
                        labels=["5-10d", "10-21d", "21-45d", "45-90d", "90d+"])
    out = (r.groupby(["tenor", "mny"], observed=True)["resid"]
           .agg(n="size", bias="mean", rmse=lambda s: float(np.sqrt(np.mean(s ** 2))),
                max_abs=lambda s: float(np.max(np.abs(s))))
           .reset_index())
    return out
