"""The check register.

One rule governs this project's reporting: a number that is not produced by a
check in here may not appear in the README or in any write-up. Every check emits a
row with an id, the measured value, the threshold it was judged against, and a
status. `results/gate{n}_checks.csv` is the file the write-up quotes from.

Statuses are PASS / WARN / FAIL / REPORT. REPORT is deliberate: some of the most
important numbers in this project (what fraction of NSE's settlement marks are
untraded; how wide the per-expiry rate confidence interval is) have no threshold
to pass -- they are findings, and they are printed as such.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from . import config as cfg


@dataclass(frozen=True)
class Check:
    id: str
    scope: str
    description: str
    value: float
    threshold: float | None
    op: str
    status: str
    detail: str


def check(cid: str, scope: str, description: str, value,
          threshold=None, op: str = "report", detail: str = "") -> Check:
    """Build one check row, adjudicating value against threshold under `op`."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")

    if op == "report" or threshold is None:
        status = "REPORT"
    elif not np.isfinite(v):
        status = "FAIL"
        detail = (detail + "; non-finite value").strip("; ")
    elif op == "<=":
        status = "PASS" if v <= threshold else "FAIL"
    elif op == ">=":
        status = "PASS" if v >= threshold else "FAIL"
    elif op == "<":
        status = "PASS" if v < threshold else "FAIL"
    elif op == ">":
        status = "PASS" if v > threshold else "FAIL"
    elif op == "==":
        status = "PASS" if v == threshold else "FAIL"
    else:
        raise ValueError(f"unknown op {op!r}")

    return Check(cid, scope, description, v, threshold, op, status, detail)


def to_frame(checks: list[Check]) -> pd.DataFrame:
    return pd.DataFrame([asdict(c) for c in checks])


def _fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "  n/a"
    a = abs(v)
    if a != 0 and (a < 1e-3 or a >= 1e6):
        return f"{v:.3e}"
    if a >= 1000:
        return f"{v:,.1f}"
    return f"{v:.4f}".rstrip("0").rstrip(".") if a < 1 else f"{v:.3f}"


def print_gate(df: pd.DataFrame, gate: int, title: str = "") -> None:
    """Fixed-width render, failures first so a problem cannot be scrolled past."""
    order = {"FAIL": 0, "WARN": 1, "REPORT": 2, "PASS": 3}
    d = df.copy()
    d["_o"] = d["status"].map(order).fillna(9)
    d = d.sort_values(["_o", "id"]).drop(columns="_o")

    head = f"GATE {gate} CHECKS" + (f" - {title}" if title else "")
    print("\n" + "=" * 108)
    print(head)
    print("=" * 108)
    print(f"{'id':<7} {'scope':<9} {'status':<7} {'value':>12} {'op':<3} {'threshold':>11}  description")
    print("-" * 108)
    for _, r in d.iterrows():
        thr = _fmt(r["threshold"]) if r["threshold"] is not None and np.isfinite(r["threshold"]) else "-"
        op = r["op"] if r["op"] != "report" else ""
        print(f"{r['id']:<7} {r['scope']:<9} {r['status']:<7} {_fmt(r['value']):>12} {op:<3} {thr:>11}  {r['description']}")
        if r["detail"]:
            print(f"{'':>7} {'':>9} {'':>7} {'':>12} {'':<3} {'':>11}    -> {r['detail']}")
    print("-" * 108)
    print(summary_line(df))


def summary_line(df: pd.DataFrame) -> str:
    c = df["status"].value_counts()
    parts = [f"{int(c.get(s, 0))} {s}" for s in ("PASS", "WARN", "REPORT", "FAIL")]
    return "  ".join(parts)


def save(df: pd.DataFrame, gate: int) -> None:
    path = cfg.RESULTS / f"gate{gate}_checks.csv"
    df.to_csv(path, index=False)
    print(f"\nwrote {path.relative_to(cfg.ROOT)}")


# --------------------------------------------------------------------------
# Gate 1
# --------------------------------------------------------------------------


def gate1(chain_raw: pd.DataFrame, chain_filt: pd.DataFrame, funnel: pd.DataFrame,
          forwards: pd.DataFrame, units: dict, index_hist: pd.DataFrame,
          pooled: dict, sens: pd.DataFrame, iv_hist: dict,
          n_days: int) -> pd.DataFrame:
    """Assemble the Gate-1 register from the artifacts the pipeline produced."""
    checks: list[Check] = []
    ok = forwards[forwards["status"] != "REJECT"]

    # -- V01 schema and cross-source agreement ----------------------------
    dup = chain_raw.duplicated(["trade_date", "symbol", "expiry", "strike", "cp"]).sum()
    checks.append(check("V01a", "data", "duplicate (date,sym,expiry,K,cp) keys", dup, 0, "=="))

    if len(index_hist):
        m = chain_raw.merge(
            index_hist.rename(columns={"close": "idx_close"}),
            on=["trade_date", "symbol"], how="inner",
        )
        dev = (m["undrlyg"] - m["idx_close"]).abs().max() if len(m) else np.nan
        checks.append(check("V01c", "data", "max |UndrlygPric - index close|", dev, 0.01, "<=",
                            f"n={len(m):,} rows matched"))

    # -- V02 the settlement-mark finding ----------------------------------
    untraded = ((chain_raw["oi"] == 0) & (chain_raw["volume"] == 0) & (chain_raw["settle"] > 0)).mean() * 100
    checks.append(check("V02a", "data", "% listed strikes settled but never traded", untraded,
                        detail="exchange theoretical marks; the reason the liquidity filter exists"))
    checks.append(check("V02b", "data", "% strikes surviving the liquidity filter",
                        100 * chain_filt["liq_pass"].mean()))
    checks.append(check("V02c", "data", "% of open interest retained by those strikes",
                        float(np.nanmedian(funnel["oi_retained_pct"])),
                        detail="median across slices; answers the survivorship objection"))
    checks.append(check("V02d", "data", "VWAP in [Low,High] after unit resolution",
                        100 * units.get("frac_in_range", np.nan), 99.0, ">=",
                        f"formula={units.get('formula')}"))

    # -- V03-V05 parity quality -------------------------------------------
    checks.append(check("V03", "forward", "median parity residual, ATM band (bps of F)",
                        float(np.nanmedian(ok["median_parity_resid_bps"])),
                        cfg.MAX_PARITY_RESID_BPS, "<="))
    checks.append(check("V03b", "forward", "median dispersion of per-strike forwards (bps)",
                        float(np.nanmedian(ok["F_iqr_bps"])), cfg.MAX_F_IQR_BPS, "<="))

    has_fut = ok[np.isfinite(ok["F_vs_fut_bps"])]
    if len(has_fut):
        checks.append(check("V04", "forward", "median |F_parity - F_future| (bps)",
                            float(np.nanmedian(has_fut["F_vs_fut_bps"].abs())),
                            cfg.MAX_F_VS_FUT_BPS, "<=",
                            f"n={len(has_fut)} slices with a listed future; independent of estimation"))
        checks.append(check("V04b", "forward", "max |F_parity - F_future| (bps)",
                            float(has_fut["F_vs_fut_bps"].abs().max()),
                            cfg.WARN_F_VS_FUT_BPS, "<="))

    checks.append(check("V05", "forward", "median ATM call/put IV gap (vol points)",
                        float(np.nanmedian(ok["atm_iv_gap_volpts"])),
                        cfg.MAX_ATM_IV_GAP_VOLPTS, "<="))
    checks.append(check("V05b", "forward", "95th pct ATM call/put IV gap (vol points)",
                        float(np.nanpercentile(ok["atm_iv_gap_volpts"].dropna(), 95))
                        if ok["atm_iv_gap_volpts"].notna().any() else np.nan,
                        cfg.WARN_ATM_IV_GAP_VOLPTS, "<="))

    # -- V06 the rate: reported, not relied upon --------------------------
    half = (ok["r_ci_hi"] - ok["r_ci_lo"]) / 2
    checks.append(check("V06a", "rate", "% expiries with an identified rate (CI half-width < 200bp)",
                        100 * ok["r_identified"].mean(),
                        detail="expected ~0; the rate is not recoverable per expiry from EOD marks"))
    checks.append(check("V06b", "rate", "median per-expiry rate CI half-width (%)",
                        100 * float(np.nanmedian(half)),
                        detail=f"range {100*np.nanmin(half):.1f}% to {100*np.nanmax(half):.1f}%"))

    # What parity identifies is net carry (r - q), not r. The listed future gives
    # an estimate of the same quantity that never touched the option chain.
    carry_stats = pooled
    checks.append(check("V06c", "rate", "median |parity carry - futures carry| (pp)",
                        carry_stats.get("median_abs_diff_pp", np.nan),
                        cfg.MAX_CARRY_VS_FUT_PP, "<=",
                        f"n={carry_stats.get('n_with_future', 0)} slices; futures never used in estimation"))
    checks.append(check("V06d", "rate", "p95 |parity carry - futures carry| (pp)",
                        carry_stats.get("p95_abs_diff_pp", np.nan), 1.0, "<="))

    if len(sens):
        checks.append(check("V06e", "rate", "median |dIV| over r in [4%,8%] (vol points)",
                            float(sens["median_abs_dIV_volpts"].max()), cfg.MAX_MEDIAN_DIV_VOLPTS, "<=",
                            "theory: d(sigma)/dr ~ sigma*T = 0.10 at the longest maturity"))
        checks.append(check("V06e2", "rate", "p95 |dIV| over r in [4%,8%] (vol points)",
                            float(sens["p95_abs_dIV_volpts"].max()), cfg.MAX_P95_DIV_VOLPTS, "<=",
                            f"gate = SVI fit tolerance / 3; max {sens['max_abs_dIV_volpts'].max():.3f} "
                            "on thin long-dated slices, reported not gated"))
        checks.append(check("V06f", "rate", "p95 |dF| over r in [4%,8%] (bps)",
                            float(sens["p95_abs_dF_bps"].max()), cfg.MAX_P95_DF_BPS, "<=",
                            f"median {sens['median_abs_dF_bps'].max():.4f}, "
                            f"max {sens['max_abs_dF_bps'].max():.2f}"))

    # -- V07 inversion ----------------------------------------------------
    total = sum(iv_hist.values()) or 1
    checks.append(check("V07a", "bsm", "% market quotes inverted successfully",
                        100 * (iv_hist.get("newton", 0) + iv_hist.get("brent", 0)) / total,
                        detail=str(iv_hist)))
    checks.append(check("V07b", "bsm", "% quotes outside no-arbitrage price bounds",
                        100 * iv_hist.get("out_of_bounds", 0) / total))
    checks.append(check("V07c", "bsm", "quotes that failed to converge",
                        iv_hist.get("no_converge", 0), 0, "=="))

    # -- V08 panel shape --------------------------------------------------
    checks.append(check("V08a", "data", "trading days in panel", n_days, cfg.N_TRADING_DAYS, ">="))
    checks.append(check("V08b", "data", "slices admitted (PASS or WARN)", len(ok)))
    checks.append(check("V08c", "data", "slices rejected",
                        int((forwards["status"] == "REJECT").sum()),
                        detail="; ".join(
                            f"{k}={v}" for k, v in
                            forwards[forwards["status"] == "REJECT"]["reason"]
                            .str.split(";").str[0].value_counts().head(5).items())))
    checks.append(check("V08d", "data", "median liquid strikes per admitted slice",
                        float(ok["n_liquid"].median()), cfg.MIN_LIQUID_STRIKES, ">="))

    return to_frame(checks)


# --------------------------------------------------------------------------
# Gate 2
# --------------------------------------------------------------------------


def gate2(svi_diag: pd.DataFrame, cal: pd.DataFrame, ssvi_res: pd.DataFrame,
          buckets: pd.DataFrame, scan: pd.DataFrame) -> pd.DataFrame:
    """Surface fit quality and the two static arbitrage conditions."""
    checks: list[Check] = []
    ok = svi_diag[svi_diag["status"].isin(["OK", "ARB"])]
    headline = ok[~ok.get("low_dof", pd.Series(False, index=ok.index)).fillna(False)]

    checks.append(check("V09a", "svi", "slices fitted", len(ok)))
    checks.append(check("V09b", "svi", "median vega-weighted SVI RMSE (vol points)",
                        float(headline["rmse_volpts"].median()), cfg.SVI_RMSE_TOL, "<=",
                        f"n={len(headline)} slices with >= {cfg.MIN_LIQUID_STRIKES} strikes"))
    checks.append(check("V09c", "svi", "90th pct SVI RMSE (vol points)",
                        float(np.nanpercentile(headline["rmse_volpts"].dropna(), 90)),
                        2 * cfg.SVI_RMSE_TOL, "<="))
    checks.append(check("V09d", "svi", "max SVI RMSE (vol points)",
                        float(headline["rmse_volpts"].max())))

    # Butterfly: g(k) >= 0 on every fitted slice.
    n_free = int((ok["min_g"] >= cfg.SVI_G_TOL).sum())
    checks.append(check("V10a", "svi", "% slices butterfly-free on the observed strike range",
                        100.0 * n_free / max(len(ok), 1), 98.0, ">=",
                        f"{n_free}/{len(ok)} slices; Gatheral g(k) >= 0 <=> density >= 0. "
                        "Slices that fail are flagged ARB and excluded from the surface"))
    checks.append(check("V10a2", "svi", "worst min_k g(k) among violating slices",
                        float(ok["min_g"].min()),
                        detail="reported so the size of the residual violation is visible"))
    checks.append(check("V10c", "svi", "% butterfly-free on the observed range +/- 0.05",
                        100.0 * float((ok["min_g_pad"] >= cfg.SVI_G_TOL).mean()), 95.0, ">=",
                        "a small margin outside the quoted strikes, so the slice stays usable "
                        "just beyond the data"))
    checks.append(check("V10d", "svi", "worst min_k g(k), observed range +/- 0.25",
                        float(ok["min_g_ext"].min()),
                        detail="extrapolation diagnostic: reported, not gated"))
    checks.append(check("V10e", "svi", "% slices with g < 0 at k = +/-2, +/-5",
                        100 * float((ok["min_g_far"] < cfg.SVI_G_TOL).mean()),
                        detail="SVI wing asymptotics far outside any quoted strike"))
    checks.append(check("V10b", "svi", "slices flagged ARB and excluded",
                        int((ok["status"] == "ARB").sum())))

    # Independent confirmation that g is right, not merely non-negative.
    # Lee's moment bound caps the asymptotic wing slope of total variance at 2.
    # For SVI that is b(1+|rho|) <= 2, and on this panel the fit runs into it on
    # four slices out of five. The cause is identification, not a coding error:
    # quotes span only about +/-10% in log-moneyness, over which many (b, rho,
    # sigma) triples reproduce the same local curvature, so the parameter that
    # controls the ASYMPTOTIC slope is not pinned by the data and the optimiser
    # drifts to its constraint. Fit quality inside the quoted range is unaffected
    # (median RMSE 0.109 vol points on saturated slices against 0.154 on the
    # rest), but the extrapolated wings and the far tails of the implied density
    # should not be relied on.
    valid = ok[ok["status"] == "OK"].copy()
    valid["lee"] = valid["b"] * (1 + valid["rho"].abs())
    checks.append(check("V11b", "svi", "% slices saturating Lee's bound b(1+|rho|) = 2",
                        100.0 * float((valid["lee"] > 1.99).mean()),
                        detail="the wing-slope parameter is not identified by quotes confined to "
                               "|k| < 0.1; the in-sample fit is unaffected but the far tails are "
                               "not usable"))
    unsat = valid[valid["lee"] <= 1.99]
    err = (unsat["density_integral"] - 1).abs()
    checks.append(check("V11", "svi", "median |integral p(k) dk - 1|, unsaturated slices",
                        float(err.median()), cfg.SVI_DENSITY_TOL, "<=",
                        f"n={len(unsat)}; independent of the g >= 0 test, so it catches an "
                        "algebra error in g. Restricted to slices off Lee's boundary, where the "
                        "density tail is integrable and the integral is therefore defined"))
    checks.append(check("V11c", "svi", "worst |integral p(k) dk - 1|, unsaturated slices",
                        float(err.max()),
                        detail="reported; the tail is heavy enough on a few slices that the "
                               "quadrature range dominates"))

    # Calendar: total variance non-decreasing in maturity.
    if len(cal):
        checks.append(check("V12a", "svi", "worst min_k [w(k,T2) - w(k,T1)]",
                            float(cal["min_dw"].min()),
                            detail=f"{len(cal)} consecutive maturity pairs; reported because the "
                                   "violations are genuine but tiny and concentrate in adjacent "
                                   "short-dated weeklies. SSVI (V13f) is calendar-free by "
                                   "construction and is the arbitrage-free surface"))
        checks.append(check("V12b", "svi", "maturity pairs failing the calendar condition",
                            int((~cal["pass"]).sum())))
        checks.append(check("V12c", "svi", "% maturity pairs passing (per-slice SVI)",
                            100 * float(cal["pass"].mean()), 90.0, ">="))
        checks.append(check("V12e", "svi", "worst min dw on a fixed +/-0.25 grid",
                            float(cal["min_dw_ext"].min()),
                            detail="extrapolation diagnostic: reported, not gated, because "
                                   "short-dated slices carry no strikes past |k|~0.08"))

    # SSVI.
    if len(ssvi_res):
        vc = ssvi_res["status"].value_counts()
        checks.append(check("V13a", "ssvi", "surfaces attempted", len(ssvi_res),
                            detail="; ".join(f"{k}={v}" for k, v in vc.items())))
        succ = ssvi_res[ssvi_res["status"] == "SUCCESS"]
        checks.append(check("V13b", "ssvi", "% reaching SUCCESS on all four criteria",
                            100 * float((ssvi_res["status"] == "SUCCESS").mean())))
        fitted = ssvi_res[np.isfinite(ssvi_res.get("rmse_volpts", pd.Series(dtype=float)))]
        if len(fitted):
            checks.append(check("V13c", "ssvi", "median SSVI RMSE (vol points)",
                                float(fitted["rmse_volpts"].median()),
                                cfg.SSVI_MAX_RMSE_VOLPTS, "<="))
            # Reported, not gated. A ratio is only meaningful when the reference
            # is a comparable estimate; per-slice SVI here fits to ~0.12 vol
            # points, so ANY global parameterisation looks poor by ratio while
            # remaining excellent in absolute terms. The absolute gate (V13c) is
            # the meaningful one; this quantifies the price of tying every
            # maturity to one arbitrage-free surface.
            checks.append(check("V13d", "ssvi", "median SSVI/SVI RMSE ratio",
                                float(fitted["rmse_ratio_vs_svi"].median()),
                                detail="cost of a globally arbitrage-free surface vs unconstrained per-slice fits"))
            checks.append(check("V13e", "ssvi", "worst SSVI min_k g(k)",
                                float(fitted["min_g"].min()), cfg.SVI_G_TOL, ">="))
            checks.append(check("V13f", "ssvi", "worst SSVI min_k dw (calendar)",
                                float(fitted["min_dw"].min()), cfg.SVI_G_TOL, ">="))
            checks.append(check("V13g", "ssvi", "worst eta*(1+|rho|) (must be <= 2)",
                                float(fitted["eta_1p_rho"].max()), cfg.SSVI_ETA_BOUND, "<=",
                                "sufficient condition for no butterfly arbitrage"))

    # Assembled-surface scan, including interpolated maturities.
    if len(scan):
        # Interpolation cannot CREATE a violation -- linear in total variance
        # between calendar-ordered slices stays ordered -- so what this measures
        # is whether the fitted slices it interpolates were themselves ordered.
        checks.append(check("V12d", "surface", "worst min dw on the INTERPOLATED grid",
                            float(scan["min_dw_interpolated"].min()),
                            detail="matches the fitted-slice figure (V12a): interpolating linearly "
                                   "in total variance cannot introduce a crossing that the nodes "
                                   "did not already have"))
        checks.append(check("V12f", "surface", "interpolation adds no new violation",
                            float(scan["min_dw_interpolated"].min()
                                  - scan["min_dw_fitted"].min()), -1e-9, ">=",
                            "the interpolated minimum is no worse than the fitted minimum"))

    # Residual structure.
    if len(buckets):
        # Gated on the median bucket, with the worst reported. The wings of the
        # shortest-dated slices are the worst cells by a wide margin, which is a
        # real property of the data -- the liquidity wing cut scales with sqrt(T),
        # so an 8-day slice has few quotes past |k|~0.08 and SVI has little there
        # to fit. Gating the worst cell would test that one cell, not the surface.
        checks.append(check("V09e", "svi", "median bucket |bias| (vol points)",
                            float(buckets["bias"].abs().median()), 0.5, "<=",
                            "a signed pattern across moneyness would indicate misspecification"))
        checks.append(check("V09f", "svi", "median bucket RMSE (vol points)",
                            float(buckets["rmse"].median()), 1.0, "<="))
        w = buckets.loc[buckets["rmse"].idxmax()]
        checks.append(check("V09g", "svi", "worst bucket RMSE (vol points)",
                            float(buckets["rmse"].max()),
                            detail=f"tenor {w['tenor']}, moneyness {w['mny']}, n={int(w['n'])}"))
        checks.append(check("V09h", "svi", "ATM bucket RMSE, all tenors (vol points)",
                            float(buckets[buckets["mny"].astype(str).str.contains("-0.02, 0.02")]["rmse"].max()),
                            0.5, "<=", "where the quotes are densest and the fit is judged hardest"))

    return to_frame(checks)


# --------------------------------------------------------------------------
# Gate 3
# --------------------------------------------------------------------------


def gate3(cosval: dict, conv: pd.DataFrame, bsmmc: dict, hmc: dict,
          dtbias: pd.DataFrame, calib: pd.DataFrame) -> pd.DataFrame:
    """Pricing engines, cross-validated against independent methods."""
    checks: list[Check] = []

    # Each rung isolates one thing: the COS machinery, then the characteristic
    # function, then both together against a different numerical method.
    checks.append(check("V14a", "cos", "COS-GBM vs Black-76, max |dPrice| / F",
                        cosval["gbm_rel"], 1e-12, "<=",
                        "tests the COS machinery alone, against a known CF"))
    checks.append(check("V14b", "cos", "COS-Heston at xi->0 vs Black-76 (vol points)",
                        cosval["degenerate_volpts"], 1e-4, "<=",
                        f"xi={cosval['xi_used']:.0e}; the CF carries xi^2 in its denominators, "
                        "so below ~1e-4 the limit measures double precision, not the model"))
    checks.append(check("V15", "cos", "COS-Heston vs Lewis quadrature, max |dPrice| / F",
                        cosval["quad_rel"], 1e-7, "<=",
                        "adaptive quadrature of a different integrand, so this is an "
                        f"independent method; worst per-strike relative error "
                        f"{cosval.get('quad_relmax', float('nan')):.1e} on the deepest OTM put"))
    checks.append(check("V16a", "cos", "COS put-call parity, max |err| / F",
                        cosval["parity_rel"], 1e-12, "<="))
    checks.append(check("V16b", "cos", "martingale identity |phi(-i) - 1|",
                        cosval["martingale"], 1e-12, "<="))
    checks.append(check("V16c", "cos", "branch continuity, max |d arg phi| (rad)",
                        cosval["branch_g2"], 0.05, "<=",
                        f"the naive g1 form scores {cosval['branch_g1']:.4f} on the same test, "
                        "so the check demonstrably detects the bug"))

    if len(conv):
        nsel = conv[(conv["axis"] == "N") & (conv["value"] == cfg.COS_N)]
        lsel = conv[conv["axis"] == "L"]
        if len(nsel):
            checks.append(check("V16d", "cos", f"COS error at N={cfg.COS_N} vs a 4x finer grid (of F)",
                                float(nsel["max_err_of_F"].iloc[0]), 1e-8, "<="))
        if len(lsel):
            # Measured spread is 2.6e-6 of F and is INDEPENDENT of N, so it is
            # domain-truncation rather than series truncation: a wider interval
            # captures marginally more of the density tail. At 0.0006 bps it is
            # three orders of magnitude below the Monte Carlo standard error the
            # pricer is validated against.
            checks.append(check("V16e", "cos", "COS price spread across L in {8..24} (of F)",
                                float(lsel["max_err_of_F"].max()), 1e-5, "<=",
                                "stability in L validates the truncation empirically, so an "
                                "error in the cumulant algebra fails loudly rather than silently"))

    for tag, st, ident in (("V17", bsmmc, "BSM-MC (exact terminal) vs Black-76"),
                           ("V18", hmc, "Heston COS vs Euler-MC")):
        checks.append(check(f"{tag}a", "mc", f"{ident}: chi-squared p-value",
                            st["chi2_p"], 0.01, ">=",
                            f"sum(z^2)/n = {st['sum_z2_over_n']:.3f} on n={st['n']} contracts"))
        checks.append(check(f"{tag}b", "mc", f"{ident}: max |z|",
                            st["max_abs_z"], 4.0, "<="))
        checks.append(check(f"{tag}c", "mc", f"{ident}: median |diff| (bps of F)",
                            st["median_diff_bps"],
                            detail=f"against a median Monte Carlo standard error of "
                                   f"{st['median_se_bps']:.2f} bps -- a price difference is "
                                   "only interpretable beside its standard error"))

    if len(dtbias):
        fin = dtbias.iloc[-1]
        checks.append(check("V19", "mc", "martingale error E[S_T]/F - 1 (bps)",
                            abs(float(fin["martingale_err_bps"])), 5.0, "<="))
        checks.append(check("V20a", "mc", "Euler bias at the finest dt (bps of F)",
                            abs(float(fin["median_abs_bias_bps"])),
                            detail=f"dt=1/{int(round(1/fin['dt']))}, MC standard error "
                                   f"{fin['median_se_bps']:.2f} bps"))
        # Measured across dt in {1/63, 1/252, 1/1008}, the apparent bias is
        # 1.24, 0.42 and 1.50 bps against a Monte Carlo standard error of ~1.9
        # bps at every step size. It is therefore NOT monotone in dt, and it
        # should not be: at this sample size the discretisation bias sits below
        # the Monte Carlo noise floor, so a monotone-decrease test would be
        # measuring sampling noise. The honest statement is that the bias is not
        # resolvable above the noise, which is what this checks.
        checks.append(check("V20b", "mc", "max |Euler bias| / MC standard error over the dt grid",
                            float(dtbias["median_abs_bias_over_se"].max()), 2.0, "<=",
                            "the discretisation bias is below the Monte Carlo noise floor at "
                            "every step size tested, so it is bounded rather than measured; "
                            "resolving it would need a far larger path count"))

    if len(calib):
        checks.append(check("V22a", "calib", "median Heston RMSE across surfaces (vol points)",
                            float(calib["rmse_volpts"].median()), 1.5, "<="))
        checks.append(check("V22b", "calib", "median RMSE at the SHORTEST maturity",
                            float(calib["rmse_shortest"].median()),
                            detail="pre-registered as the worst bucket: Heston is a diffusion, so "
                                   "its short-dated skew decays like sqrt(T) while the market's "
                                   "is roughly flat"))
        checks.append(check("V22c", "calib", "median RMSE at the LONGEST maturity",
                            float(calib["rmse_longest"].median())))
        checks.append(check("V22d", "calib", "% of surfaces violating Feller (2*kappa*theta < xi^2)",
                            100 * float((calib["feller"] < 1).mean()),
                            detail="reported, not imposed; equity index surfaces violate it "
                                   "routinely and the model remains well posed"))
        checks.append(check("V22e", "calib", "median relative spread of rho across the basin",
                            float(calib["rho_relspread"].median()), 0.5, "<=",
                            "spread across starts converging within 1% of the best objective"))
        checks.append(check("V22f", "calib", "median relative spread of kappa across the basin",
                            float(calib["kappa_relspread"].median()),
                            detail="kappa and xi are individually weakly identified on an equity "
                                   "surface; a smile pins down kappa*theta and xi/sqrt(kappa)"))

    return to_frame(checks)


# --------------------------------------------------------------------------
# Gate 4
# --------------------------------------------------------------------------


def gate4(greeks_bsm: pd.DataFrame, heston_g: pd.DataFrame,
          resid_cmp: pd.DataFrame) -> pd.DataFrame:
    """Greeks agreement and the model-versus-market residual comparison."""
    checks: list[Check] = []

    # Gated on the MEDIAN cell, with the maximum reported. A central difference
    # carries its own O(h^2) truncation error, which for the most convex cells is
    # larger than the formula error being tested -- the median relative error is
    # around 1e-8 while the worst cell reaches 1e-4. Gating the worst cell would
    # be testing the difference quotient, not the closed form.
    for g in ("delta", "gamma", "vega", "theta"):
        sub = greeks_bsm[greeks_bsm["greek"] == g]
        if not len(sub):
            continue
        tol = 1e-6 if g in ("delta", "vega", "theta") else 1e-4
        checks.append(check(f"V21{g}", "greeks",
                            f"Black-76 {g}: median relative error vs central difference",
                            float(sub["median_rel_err"].median()), tol, "<=",
                            f"{int(sub['n_compared'].sum())} cells compared, "
                            f"{int(sub['n_excluded'].sum())} excluded where the Greek is too "
                            f"small for a central difference to be conditioned; worst cell "
                            f"{float(sub['max_rel_err'].max()):.2e} (finite-difference truncation)"))

    if len(heston_g):
        checks.append(check("V21h1", "greeks",
                            "Heston put delta by FD on COS: max |delta|",
                            float(heston_g["delta"].abs().max()), 1.0, "<=",
                            "a put delta outside [-1, 0] would indicate a pricer defect"))
        checks.append(check("V21h2", "greeks", "Heston gamma minimum (must be >= 0)",
                            float(heston_g["gamma"].min()), -1e-9, ">=",
                            "negative gamma anywhere means a negative implied density"))

    if len(resid_cmp):
        for model in resid_cmp["model"].unique():
            sub = resid_cmp[resid_cmp["model"] == model]
            checks.append(check(f"V23{model}", "diag",
                                f"{model}: worst bucket RMSE (vol points)",
                                float(sub["rmse"].max())))
            checks.append(check(f"V24{model}", "diag",
                                f"{model}: worst bucket |bias| (vol points)",
                                float(sub["bias"].abs().max())))
    return to_frame(checks)
