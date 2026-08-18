"""Gate runners: compute the artifacts, print the tables, save the register.

Each gate is a hard stop. Nothing downstream of a gate runs until its checks
have been reviewed, because a surface fitted to a broken forward is worse than
no surface -- it looks fine and is wrong.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time

import numpy as np
import pandas as pd

from . import bsm
from . import config as cfg
from . import data_io as io
from . import forwards as fwd
from . import validation as val


def _banner(txt: str) -> None:
    print("\n" + "=" * 108)
    print(txt)
    print("=" * 108)


def _show(df: pd.DataFrame, n: int | None = None, **fmt) -> None:
    with pd.option_context("display.width", 250, "display.max_columns", 60,
                           "display.max_rows", n or 200):
        print(df.to_string(index=False))


def cached_days() -> list[dt.date]:
    """Trading days already in the raw cache -- no network."""
    days = []
    for p in sorted(cfg.RAW_FO.glob("fo_*.zip")):
        days.append(dt.datetime.strptime(p.stem.split("_")[1], "%Y%m%d").date())
    return sorted(days)


def cached_index_days() -> list[dt.date]:
    return sorted(dt.datetime.strptime(p.stem.split("_")[1], "%Y%m%d").date()
                  for p in cfg.RAW_INDEX.glob("idx_*.csv"))


def run_gate1(quick: bool = False) -> dict:
    t0 = time.time()
    days = cached_days()
    idx_days = cached_index_days()

    # ---- 1. manifest -----------------------------------------------------
    _banner("GATE 1.1  DOWNLOAD MANIFEST")
    man = io._load_manifest()
    fo = man[man["url"].str.contains("/fo/")]
    ix = man[man["url"].str.contains("/indices/")]
    print(f"  F&O bhavcopy   : {len(fo[fo.http_status==200]):>4} files, "
          f"{len(fo[fo.http_status==404]):>3} x 404 (non-trading), "
          f"{fo['bytes'].sum()/1e6:,.1f} MB")
    print(f"  index closes   : {len(ix[ix.http_status==200]):>4} files, "
          f"{len(ix[ix.http_status==404]):>3} x 404, {ix['bytes'].sum()/1e6:,.1f} MB")
    print(f"  option panel   : {days[0]} .. {days[-1]}  ({len(days)} trading days)")
    print(f"  index history  : {idx_days[0]} .. {idx_days[-1]}  ({len(idx_days)} trading days)")
    print(f"  calendar derived from 404s; every file sha256-verified on load")

    # ---- 2. load ---------------------------------------------------------
    units = io.resolve_units(io.load_fo_bhavcopy(cfg.RAW_FO / f"fo_{days[-1]:%Y%m%d}.zip"))
    chain = io.build_chain(days, units=units)
    futures = io.build_futures(days)
    index_hist = io.build_index_history(idx_days)

    _banner("GATE 1.2  UNIT RESOLUTION  (how to read TtlTrfVal / TtlTradgVol)")
    print("  Scored by the fraction of traded rows whose implied VWAP lands inside")
    print("  that row's own [Low, High]. A wrong reading cannot pass this test.\n")
    for k, v in sorted(units["scores"].items(), key=lambda x: -x[1]):
        mark = "  <-- selected" if k == units["formula"] else ""
        print(f"    {k:<26} {v:6.4f}{mark}")
    print(f"\n  => TtlTrfVal is NOTIONAL turnover including the strike, on CONTRACTS:")
    print(f"     premium_vwap = TtlTrfVal / (TtlTradgVol * lot) - strike     (n={units['n']:,})")
    print(f"     OpnIntrst is in UNITS, so OI thresholds are applied as oi/lot (contracts).")

    _banner("GATE 1.3  RAW UNIVERSE")
    uni = (chain.groupby("symbol")
           .agg(rows=("strike", "size"), dates=("trade_date", "nunique"),
                expiries=("expiry", "nunique"), strikes=("strike", "nunique"),
                oi_total=("oi", "sum"), vol_total=("volume", "sum"))
           .reset_index())
    uni["pct_settled_untraded"] = [
        100 * ((g["oi"] == 0) & (g["volume"] == 0) & (g["settle"] > 0)).mean()
        for _, g in chain.groupby("symbol")]
    _show(uni.round(2))
    print("\n  pct_settled_untraded is the finding this project is built on: NSE publishes a")
    print("  settlement price for strikes that never traded and carry no open interest.")
    print("  Those marks are exchange theoretical values, so fitting them recovers NSE's")
    print("  model rather than the market.")

    # ---- 3. filter -------------------------------------------------------
    filt, funnel = io.apply_liquidity_filter(chain)

    _banner("GATE 1.4  LIQUIDITY FUNNEL")
    tot = io.funnel_totals(filt)
    _show(tot.round(2))

    admitted = funnel[funnel["n_pass"] >= cfg.MIN_LIQUID_STRIKES]
    print(f"\n  Panel-wide the filter keeps {100*filt['liq_pass'].mean():.1f}% of listed strikes, "
          f"carrying {tot['pct_oi'].iloc[-1]:.1f}% of open interest and "
          f"{tot['pct_volume'].iloc[-1]:.1f}% of volume.")
    print("  The volume figure is low by design and should not be read as lost information.")
    print("  The stages that account for it:")
    vol_drop = (-tot["pct_volume"].diff()).fillna(0.0)
    why = {
        "F2_dte": "NSE volume concentrates overwhelmingly in the expiring contract",
        "F8_stale": "settlement mark far from where the contract actually traded",
        "F9_wing": "strikes beyond four standard deviations of the slice's own move",
        "F6_trades": "fewer than 25 prints behind the mark",
        "F3_price": "quoted under 0.50, where one tick is a large share of the price",
        "F7_oi_min": "open interest under 100 contracts",
    }
    for i in vol_drop.sort_values(ascending=False).head(3).index:
        st = tot.loc[i, "stage"]
        if vol_drop[i] <= 0.05:
            continue
        print(f"    - {st:<10} removes {vol_drop[i]:5.1f}pp of panel volume  ({why.get(st, '')})")
    print(f"  Within the {len(admitted)} slices that survive with >= {cfg.MIN_LIQUID_STRIKES} strikes,")
    print(f"  the retained strikes carry a median {admitted['oi_retained_pct'].median():.1f}% of that")
    print("  slice's open interest -- that is the figure that answers the survivorship objection.")

    # ---- 4. threshold sensitivity ---------------------------------------
    _banner("GATE 1.5  THRESHOLD SENSITIVITY  (swept once, then frozen in config.py)")
    print("  median_strikes is taken over slices with 5 <= dte <= 90; the long-dated tail")
    print("  (expiries out to 2031) is listed but never trades and would swamp the median.\n")
    sweep = []
    for nt in (10, 25, 50):
        for oi in (100, 500, 2000):
            f2, fn2 = io.apply_liquidity_filter(chain, min_n_trades=nt, min_oi=oi)
            viable = fn2[(fn2["dte"] >= cfg.MIN_DTE) & (fn2["dte"] <= 90)]
            sweep.append({
                "min_n_trades": nt, "min_oi_contracts": oi,
                "pct_strikes": 100 * f2["liq_pass"].mean(),
                "pct_oi": 100 * f2.loc[f2.liq_pass, "oi"].sum() / f2["oi"].sum(),
                "median_strikes": float(viable["n_pass"].median()),
                "slices_ge_12": int((fn2["n_pass"] >= cfg.MIN_LIQUID_STRIKES).sum()),
            })
    sweep = pd.DataFrame(sweep)
    _show(sweep.round(2))
    print(f"\n  FROZEN: min_n_trades={cfg.MIN_N_TRADES}, min_oi_contracts={cfg.MIN_OI_CONTRACTS}")
    print("  Chosen from this sweep and then applied identically to every date. See config.py")
    print("  for the justification of each threshold.")

    # ---- 5. forwards -----------------------------------------------------
    _banner("GATE 1.6  FORWARD + RATE PER SLICE")
    t1 = time.time()
    fw = fwd.estimate_forwards(filt, futures, r=cfg.R_REF)
    print(f"  ({time.time()-t1:.0f}s for {len(fw)} slices)")
    ok = fw[fw["status"] != "REJECT"]

    summ = (ok.groupby("symbol").agg(
        slices=("slice_id", "size"),
        med_n_liquid=("n_liquid", "median"),
        med_n_band=("n_band", "median"),
        med_F_iqr_bps=("F_iqr_bps", "median"),
        med_parity_bps=("median_parity_resid_bps", "median"),
        med_atm_gap_volpts=("atm_iv_gap_volpts", "median"),
        p95_atm_gap_volpts=("atm_iv_gap_volpts", lambda s: np.nanpercentile(s.dropna(), 95)),
    ).reset_index())
    _show(summ.round(3))

    hasf = ok[np.isfinite(ok["F_vs_fut_bps"])]
    print("\n  Parity forward vs listed index future (independent; not used in estimation):")
    vf = (hasf.groupby("symbol")["F_vs_fut_bps"]
          .agg(n="size", median="median", mean="mean",
               p95=lambda s: np.nanpercentile(s.abs(), 95), max_abs=lambda s: s.abs().max())
          .reset_index())
    _show(vf.round(2))

    print("\n  Sample (most recent date):")
    last = ok[ok["trade_date"] == ok["trade_date"].max()]
    cols = ["symbol", "expiry", "dte", "n_liquid", "n_paired", "n_band", "F", "F_iqr_bps",
            "F_fut", "F_vs_fut_bps", "atm_iv_ce", "atm_iv_pe", "atm_iv_gap_volpts",
            "median_parity_resid_bps", "r_hat", "r_ci_lo", "r_ci_hi", "r_identified", "status"]
    s = last[cols].copy()
    s["expiry"] = s["expiry"].dt.strftime("%m-%d")
    for c in ("atm_iv_ce", "atm_iv_pe"):
        s[c] = (s[c] * 100).round(2)
    for c in ("r_hat", "r_ci_lo", "r_ci_hi"):
        s[c] = (s[c] * 100).round(0)
    _show(s.round(2))

    # ---- 6. the rate -----------------------------------------------------
    _banner("GATE 1.7  THE IMPLIED RATE: NOT IDENTIFIED PER EXPIRY")
    ok = ok.copy()
    ok["ci_half_pct"] = 100 * (ok["r_ci_hi"] - ok["r_ci_lo"]) / 2
    ok["dte_bucket"] = pd.cut(ok["dte"], [0, 10, 21, 45, 90, 10000],
                              labels=["5-10d", "10-21d", "21-45d", "45-90d", "90d+"])
    rt = (ok.groupby("dte_bucket", observed=True)
          .agg(n=("slice_id", "size"),
               median_r_pct=("r_hat", lambda s: 100 * np.nanmedian(s)),
               median_ci_half_pct=("ci_half_pct", "median"),
               pct_identified=("r_identified", lambda s: 100 * s.mean()))
          .reset_index())
    _show(rt.round(2))
    print("\n  se(r) ~ se(D)/T, so the confidence interval collapses as maturity grows -- exactly")
    print("  the pattern above. Per expiry the rate is not recoverable from EOD settlement marks;")
    print("  we report that rather than publishing a point estimate it cannot support.")

    _banner("GATE 1.7b  WHAT IS IDENTIFIED: NET CARRY, NOT THE RATE")
    carry_tbl, carry_stats = fwd.carry_term_structure(fw)
    _show(carry_tbl.round(2))
    print(f"\n  Parity carry vs futures-implied carry, same expiry "
          f"(n={carry_stats['n_with_future']} slices):")
    print(f"    median |diff| {carry_stats['median_abs_diff_pp']:.3f} pp   "
          f"p95 {carry_stats['p95_abs_diff_pp']:.3f} pp   "
          f"max {carry_stats['max_abs_diff_pp']:.3f} pp")
    print("\n  An index forward satisfies F = S*exp((r-q)T), so the options pin down the NET")
    print("  carry and cannot separate funding from dividend yield. We report carry, and")
    print("  cross-check it against the listed future -- a quantity that never entered the")
    print("  estimation. Claiming an options-implied risk-free rate would assert an")
    print("  identification this data does not support.")

    if not quick:
        t1 = time.time()
        sens, sens_detail = fwd.rate_sensitivity(filt, futures)
        print(f"\n  Rate invariance ({time.time()-t1:.0f}s) -- refitting the whole panel at each r:")
        _show(sens.round(4))
        print("\n  Across r in [4%, 8%] the typical slice barely moves. The maximum lands on a")
        print("  few thin long-dated slices, where r*T is largest and the quotes are weakest;")
        print("  the p95 is the figure gated, and the maximum is reported beside it.")
    else:
        sens = pd.DataFrame()

    # ---- 7. inversion ----------------------------------------------------
    _banner("GATE 1.8  IMPLIED-VOL INVERSION")
    quotes = fwd.build_quotes(filt, fw)
    liq = filt[filt["liq_pass"]].merge(
        fw[["slice_id", "F", "D", "status"]], on="slice_id", how="inner")
    liq = liq[liq["status"] != "REJECT"]
    _, st = bsm.implied_vol(liq["settle"].to_numpy(float), liq["F"].to_numpy(float),
                            liq["strike"].to_numpy(float), liq["T"].to_numpy(float),
                            liq["D"].to_numpy(float), liq["cp"].to_numpy())
    hist = bsm.status_histogram(st)
    print(f"  inversion status over {len(liq):,} filtered quotes: {hist}")
    print(f"  vols assembled for the surface: {len(quotes):,} strike-level points")
    if "blend_gap_volpts" in quotes and quotes["blend_gap_volpts"].notna().any():
        bg = quotes["blend_gap_volpts"].dropna()
        print(f"  call/put disagreement inside the blend band: median {bg.median():.3f}, "
              f"p95 {np.percentile(bg,95):.3f} vol points  (n={len(bg):,})")
    print(f"  source mix: {quotes['iv_source'].value_counts().to_dict()}")

    # ---- 8. figures ------------------------------------------------------
    _banner("GATE 1.9  FIGURES")
    from . import plots
    for fn, args in ((plots.g1a_liquidity, (filt, fw)),
                     (plots.g1b_synthetic_forwards, (filt, fw)),
                     (plots.g1c_rate_identification, (fw,))):
        p = fn(*args)
        print(f"  wrote {p.relative_to(cfg.ROOT)}")

    # ---- 9. register -----------------------------------------------------
    checks = val.gate1(chain, filt, funnel, fw, units, index_hist,
                       carry_stats, sens, hist, len(days))
    val.print_gate(checks, 1, "data path, forwards, inversion")
    val.save(checks, 1)

    # ---- persist ---------------------------------------------------------
    filt.to_csv(cfg.PROCESSED / "chain.csv.gz", index=False, compression="gzip")
    quotes.to_csv(cfg.PROCESSED / "quotes.csv.gz", index=False, compression="gzip")
    fw.to_csv(cfg.RESULTS / "gate1_forwards.csv", index=False)
    funnel.to_csv(cfg.RESULTS / "gate1_funnel.csv", index=False)
    sweep.to_csv(cfg.RESULTS / "gate1_threshold_sweep.csv", index=False)
    carry_tbl.to_csv(cfg.RESULTS / "gate1_carry.csv", index=False)
    if len(sens):
        sens.to_csv(cfg.RESULTS / "gate1_rate_sensitivity.csv", index=False)
    index_hist.to_csv(cfg.PROCESSED / "index_history.csv.gz", index=False, compression="gzip")
    print(f"\ntotal {time.time()-t0:.0f}s")

    return {"chain": chain, "filt": filt, "funnel": funnel, "forwards": fw,
            "quotes": quotes, "units": units, "checks": checks,
            "index_hist": index_hist, "sens": sens, "carry": carry_tbl,
            "futures": futures}


def run_gate2(reuse_fits: bool = False) -> dict:
    """Fit the surface and certify it against both static arbitrage conditions."""
    import pickle

    from . import plots
    from . import ssvi as ssvi_mod
    from . import surface as surf_mod
    from . import svi as svi_mod

    t0 = time.time()
    quotes = pd.read_csv(cfg.PROCESSED / "quotes.csv.gz", parse_dates=["trade_date", "expiry"])
    fw = pd.read_csv(cfg.RESULTS / "gate1_forwards.csv", parse_dates=["trade_date", "expiry"])
    fw = fw[fw["status"] != "REJECT"]

    # ---- SVI slices ------------------------------------------------------
    _banner("GATE 2.1  SVI SLICE FITS  (quasi-explicit, then constrained polish)")
    ppath = cfg.PROCESSED / "svi_params.pkl"
    dpath = cfg.RESULTS / "gate2_svi_params.csv"
    if reuse_fits and ppath.exists() and dpath.exists():
        # Re-adjudicating the register should not cost a fresh fit of every slice.
        with open(ppath, "rb") as fh:
            params = pickle.load(fh)
        diag = pd.read_csv(dpath, parse_dates=["trade_date", "expiry"])
        print(f"  (reusing {len(params)} cached slice fits)")
    else:
        t1 = time.time()
        params, diag = svi_mod.fit_all_slices(quotes, fw)
        print(f"  ({time.time()-t1:.0f}s for {len(diag)} slices, {len(params)} fitted)")
    ok = diag[diag["status"].isin(["OK", "ARB"])].copy()
    ok["low_dof"] = ok["low_dof"].fillna(False)
    head = ok[~ok["low_dof"]]

    _show(head.groupby("symbol").agg(
        slices=("slice_id", "size"), med_n=("n", "median"),
        med_rmse=("rmse_volpts", "median"),
        p90_rmse=("rmse_volpts", lambda s: float(np.nanpercentile(s, 90))),
        max_rmse=("rmse_volpts", "max"),
        worst_min_g=("min_g", "min"),
        worst_dens_err=("density_integral", lambda s: float((s - 1).abs().max())),
    ).reset_index().round(4))
    print(f"\n  polish outcome: {ok['polish_used'].value_counts().to_dict()}")
    print(f"  RMSE is vega-weighted, in vol points, over slices with at least "
          f"{cfg.MIN_LIQUID_STRIKES} strikes (n={len(head)}).")

    # ---- butterfly -------------------------------------------------------
    _banner("GATE 2.2  BUTTERFLY ARBITRAGE  (Gatheral g(k) >= 0)")
    print(f"  worst min_k g(k) over {len(ok)} slices : {ok['min_g'].min():.3e}")
    print(f"  slices with a violation               : {(ok['status'] == 'ARB').sum()}")
    print(f"  worst |integral p(k) dk - 1|          : {(ok['density_integral']-1).abs().max():.3e}")
    print("\n  The density integral is the independent check: a sign or algebra error in g")
    print("  would still pass a 'min g >= 0' test but would not integrate to one.")

    # ---- calendar --------------------------------------------------------
    _banner("GATE 2.3  CALENDAR ARBITRAGE  (total variance non-decreasing in T)")
    cal = svi_mod.calendar_check(params, diag)
    print(f"  consecutive maturity pairs checked : {len(cal)}")
    print(f"  passing                            : {int(cal['pass'].sum())} "
          f"({100*cal['pass'].mean():.1f}%)")
    print(f"  worst min_k [w(k,T2) - w(k,T1)]    : {cal['min_dw'].min():.3e}")
    print(f"  same test on a fixed +/-0.25 grid   : {cal['min_dw_ext'].min():.3e} "
          f"({100*(cal['min_dw_ext'] < cfg.SVI_G_TOL).mean():.0f}% would fail)")
    print("  The headline test uses the overlap of the two slices' observed strike ranges.")
    print("  The wing cut scales with sqrt(T), so a fixed wide grid compares an 8-day fit")
    print("  against a 90-day fit's extrapolation over most of its width.")
    if (~cal["pass"]).any():
        print("\n  worst violations:")
        _show(cal[~cal["pass"]].nsmallest(6, "min_dw")[
            ["trade_date", "symbol", "T_near", "T_far", "min_dw", "argmin_k"]].round(5))

    # ---- SSVI ------------------------------------------------------------
    _banner("GATE 2.4  SSVI GLOBAL SURFACE  (attempted first; SVI is the fallback)")
    t1 = time.time()
    ssvi_fits, ssvi_res = ssvi_mod.fit_surface_by_date(quotes, diag)
    print(f"  ({time.time()-t1:.0f}s for {len(ssvi_res)} (date, symbol) surfaces)")
    if len(ssvi_res):
        _show(ssvi_res.groupby(["symbol", "status"]).size().rename("n").reset_index())
        fitted = ssvi_res[np.isfinite(ssvi_res.get("rmse_volpts", pd.Series(dtype=float)))]
        if len(fitted):
            _show(fitted.groupby("symbol").agg(
                n=("rmse_volpts", "size"),
                med_maturities=("n_maturities", "median"),
                med_rmse=("rmse_volpts", "median"),
                med_ratio_vs_svi=("rmse_ratio_vs_svi", "median"),
                med_rho=("rho", "median"), med_eta=("eta", "median"),
                med_gamma=("gamma", "median"),
                worst_min_g=("min_g", "min"), worst_min_dw=("min_dw", "min"),
                med_basin=("n_basin", "median"),
            ).reset_index().round(4))
        if (ssvi_res["status"] != "SUCCESS").any():
            print("\n  reasons for non-SUCCESS:")
            for k, v in ssvi_res[ssvi_res["status"] != "SUCCESS"]["reason"].value_counts().head(6).items():
                print(f"    {v:>4}  {k}")

    # ---- assembled surface ----------------------------------------------
    _banner("GATE 2.5  ASSEMBLED SURFACE  (interpolated maturities certified too)")
    kr = {r["slice_id"]: (r["k_min"], r["k_max"])
          for _, r in diag.dropna(subset=["k_min"]).iterrows()}
    scans = []
    for (d, sym), g in fw.groupby(["trade_date", "symbol"], sort=False):
        sp = {s: params[s] for s in g["slice_id"] if s in params}
        if len(sp) < 2:
            continue
        sc = surf_mod.arb_scan(surf_mod.build_surface(sp, fw, kind="svi", k_ranges=kr))
        sc.update({"trade_date": d, "symbol": sym})
        scans.append(sc)
    scan = pd.DataFrame(scans)
    if len(scan):
        _show(scan.groupby("symbol").agg(
            surfaces=("min_g", "size"), worst_min_g=("min_g", "min"),
            worst_dw_fitted=("min_dw_fitted", "min"),
            worst_dw_interp=("min_dw_interpolated", "min"),
            worst_density_err=("worst_density_err", "max")).reset_index().round(6))
        print("\n  Interpolation is linear in total variance at fixed k, which cannot create a")
        print("  calendar arbitrage between two calendar-ordered slices. The scan confirms it.")

    # ---- residual structure ---------------------------------------------
    _banner("GATE 2.6  FIT ERROR BY MONEYNESS AND TENOR")
    buckets = surf_mod.residual_buckets(quotes, params, fw)
    _show(buckets.round(3))
    print("\n  Bias matters more than RMSE here: a signed pattern across moneyness is")
    print("  misspecification, symmetric scatter is noise.")

    # ---- figures ---------------------------------------------------------
    _banner("GATE 2.7  FIGURES")
    for p in (plots.g2a_smiles(quotes, params, fw, ssvi_fits),
              plots.g2b_calendar(params, fw),
              plots.g2d_residuals(buckets)):
        print(f"  wrote {p.relative_to(cfg.ROOT)}")
    last = fw[(fw["trade_date"] == fw["trade_date"].max())
              & (fw["symbol"] == cfg.PRIMARY_SYMBOL)]
    sp = {s: params[s] for s in last["slice_id"] if s in params}
    if len(sp) >= 2:
        p = plots.g2c_surface(surf_mod.build_surface(sp, fw, kind="svi", k_ranges=kr),
                              symbol=cfg.PRIMARY_SYMBOL)
        print(f"  wrote {p.relative_to(cfg.ROOT)}")

    # ---- register --------------------------------------------------------
    checks = val.gate2(diag, cal, ssvi_res, buckets, scan)
    val.print_gate(checks, 2, "surface fit and static arbitrage")
    val.save(checks, 2)

    diag.to_csv(cfg.RESULTS / "gate2_svi_params.csv", index=False)
    cal.to_csv(cfg.RESULTS / "gate2_calendar.csv", index=False)
    ssvi_res.to_csv(cfg.RESULTS / "gate2_ssvi.csv", index=False)
    buckets.to_csv(cfg.RESULTS / "gate2_residual_buckets.csv", index=False)
    scan.to_csv(cfg.RESULTS / "gate2_surface_scan.csv", index=False)
    with open(cfg.PROCESSED / "svi_params.pkl", "wb") as fh:
        pickle.dump(params, fh)
    print(f"\ntotal {time.time()-t0:.0f}s")
    return {"params": params, "diag": diag, "cal": cal, "ssvi": ssvi_res,
            "buckets": buckets, "scan": scan, "quotes": quotes, "forwards": fw}


def _calib_dates(fw: pd.DataFrame, n: int) -> list:
    """Evenly spaced dates across the panel, so the sample is not end-loaded."""
    ds = sorted(fw[fw["symbol"] == cfg.PRIMARY_SYMBOL]["trade_date"].unique())
    if n >= len(ds):
        return ds
    idx = np.linspace(0, len(ds) - 1, n).round().astype(int)
    return [ds[i] for i in sorted(set(idx))]


def run_gate3(n_calib_dates: int = 10, reuse_calib: bool = False) -> dict:
    """Price under Black-76 and Heston, and cross-validate every engine."""
    from . import cos as cos_mod
    from . import heston as H
    from . import heston_calib as hc
    from . import mc as mc_mod
    from . import plots

    t0 = time.time()
    quotes = pd.read_csv(cfg.PROCESSED / "quotes.csv.gz", parse_dates=["trade_date", "expiry"])
    fw = pd.read_csv(cfg.RESULTS / "gate1_forwards.csv", parse_dates=["trade_date", "expiry"])
    fw = fw[fw["status"] != "REJECT"]

    F, D, T = 24000.0, 0.985, 0.25
    K = F * np.exp(np.linspace(-0.25, 0.25, 21))
    pref = H.HestonParams(v0=0.04, kappa=1.5, theta=0.045, xi=0.6, rho=-0.7)

    # ---- COS validation ladder -------------------------------------------
    _banner("GATE 3.1  COS VALIDATION LADDER  (each rung isolates one thing)")
    gbm_err = max(float(np.abs(cos_mod.cos_price_gbm(F, K, T, D, cp, 0.20)
                               - bsm.black76(F, K, T, 0.20, D, cp)).max())
                  for cp in ("CE", "PE"))
    p_deg = H.HestonParams(0.04, 1.0, 0.04, H.XI_DEGENERATE, 0.0)
    px_deg = cos_mod.cos_price_heston(F, K, T, D, "PE", p_deg)
    iv_deg, _ = bsm.implied_vol(px_deg, F, K, T, D, "PE", bound_eps=0.0)
    deg_volpts = float(np.nanmax(np.abs(iv_deg - 0.20)) * 100)

    q_ref = H.heston_price_quad(F, K, T, D, "PE", pref)
    c_ref = cos_mod.cos_price_heston(F, K, T, D, "PE", pref)
    # Measured as an absolute price difference scaled by the forward, not as a
    # relative error: the deepest out-of-the-money put here is worth 0.19% of the
    # forward, so a relative measure reports the same absolute discrepancy as
    # 5e-6 there and 4e-8 at the money. The absolute difference is in fact
    # constant across strikes (COS series truncation at N=512), so scaling by F
    # is the measure that reflects what it costs a price.
    quad_abs = float(np.max(np.abs(c_ref - q_ref)))
    quad_rel = quad_abs / F
    quad_relmax = float(np.max(np.abs((c_ref - q_ref) / np.maximum(q_ref, 1e-12))))

    call = cos_mod.cos_price_heston(F, K, T, D, "CE", pref)
    parity_rel = float(np.max(np.abs((call - c_ref) - D * (F - K))) / F)

    cosval = {
        "gbm_rel": gbm_err / F,
        "degenerate_volpts": deg_volpts,
        "xi_used": H.XI_DEGENERATE,
        "quad_rel": quad_rel, "quad_relmax": quad_relmax,
        "parity_rel": parity_rel,
        "martingale": H.martingale_error(T, pref),
        "branch_g2": H.branch_continuity(3.0, H.HestonParams(0.09, 0.3, 0.10, 1.5, -0.8), trap=True),
        "branch_g1": H.branch_continuity(3.0, H.HestonParams(0.09, 0.3, 0.10, 1.5, -0.8), trap=False),
    }
    print(f"  1. COS machinery, GBM CF vs Black-76      : {cosval['gbm_rel']:.3e}  (relative to F)")
    print(f"  2. Heston CF at xi={H.XI_DEGENERATE:.0e} vs Black-76     : "
          f"{deg_volpts:.3e} vol points")
    print(f"  3. COS vs Lewis quadrature (independent)  : {quad_rel:.3e}  (of F; "
          f"worst per-strike relative {quad_relmax:.1e} on the deepest OTM put)")
    print(f"  4. COS put-call parity                    : {parity_rel:.3e}  (relative to F)")
    print(f"  5. martingale |phi(-i) - 1|               : {cosval['martingale']:.3e}")
    print(f"\n  little Heston trap, tau=3, xi=1.5:")
    print(f"     g2 form (used)  max |d arg phi| = {cosval['branch_g2']:.4f} rad")
    print(f"     g1 form (naive) max |d arg phi| = {cosval['branch_g1']:.4f} rad  <- positive control")

    _banner("GATE 3.2  COS CONVERGENCE  (justifies N and L numerically)")
    conv = cos_mod.cos_convergence(F, K, T, D, pref)
    _show(conv.round(14))
    print(f"\n  Chosen N={cfg.COS_N}, L={cfg.COS_L}. Stability across L is what validates the")
    print("  truncation: an error in the cumulant formulas would move the price here.")

    # ---- Monte Carlo ------------------------------------------------------
    _banner("GATE 3.3  BSM MONTE CARLO vs CLOSED FORM  (tests the estimator itself)")
    b = mc_mod.mc_bsm(F, K, T, D, "PE", 0.20, n_pairs=cfg.MC_N_PAIRS)
    bst = mc_mod.agreement_stats(b)
    print("  exact terminal simulation, so there is no discretisation bias by construction")
    print(f"  {  {k: round(v, 4) for k, v in bst.items()} }")

    _banner("GATE 3.4  HESTON: COS vs FULL-TRUNCATION EULER MONTE CARLO")
    m = mc_mod.mc_heston_euler(F, K, T, D, "PE", pref, n_pairs=cfg.MC_N_PAIRS)
    cmp_ = mc_mod.compare(c_ref, m, F)
    hst = mc_mod.agreement_stats(cmp_)
    print(f"  {  {k: round(v, 4) for k, v in hst.items()} }")
    print(f"\n  Agreement is stated as z = (COS - MC)/SE, never as a bare difference:")
    print(f"  median |diff| {hst['median_diff_bps']:.2f} bps against a median standard error")
    print(f"  of {hst['median_se_bps']:.2f} bps, chi-squared p = {hst['chi2_p']:.3f}.")

    _banner("GATE 3.5  EULER DISCRETISATION BIAS  (measured, not assumed)")
    dtb = mc_mod.dt_bias_study(F, K, T, D, pref, c_ref)
    _show(dtb.round(4))
    print(f"\n  Feller ratio of the test parameters: 2*kappa*theta/xi^2 = {pref.feller():.3f}")
    print("  Below 1 the variance process can reach zero, which is where full-truncation")
    print("  Euler is biased. The bias shrinks as dt is refined, as shown above.")

    # ---- calibration ------------------------------------------------------
    _banner(f"GATE 3.6  HESTON CALIBRATION TO THE MARKET SURFACE  ({cfg.PRIMARY_SYMBOL})")
    dates = _calib_dates(fw, n_calib_dates)
    cpath = cfg.RESULTS / "gate3_heston_calib.csv"
    ppath = cfg.RESULTS / "gate3_heston_per_maturity.csv"
    if reuse_calib and cpath.exists() and ppath.exists():
        # Re-adjudicating the check register should not cost a fresh calibration.
        calib = pd.read_csv(cpath, parse_dates=["trade_date"])
        per_mat = pd.read_csv(ppath, parse_dates=["trade_date"])
        print(f"  (reusing {len(calib)} cached calibrations)")
    else:
        t1 = time.time()
        rows, per_rows = [], []
        for d in dates:
            sl = hc.slices_from_quotes(quotes, fw, d, cfg.PRIMARY_SYMBOL)
            if len(sl) < 3:
                continue
            p, res = hc.calibrate(sl)
            if p is None:
                continue
            r = {"trade_date": d, "symbol": cfg.PRIMARY_SYMBOL}
            r.update(res["info"])
            rows.append(r)
            pm = res["per_maturity"].copy()
            pm["trade_date"] = d
            per_rows.append(pm)
        calib = pd.DataFrame(rows)
        per_mat = pd.concat(per_rows, ignore_index=True) if per_rows else pd.DataFrame()
        print(f"  ({time.time()-t1:.0f}s for {len(calib)} surfaces across the panel)")
    if len(calib):
        _show(calib[["trade_date", "n_maturities", "v0", "kappa", "theta", "xi", "rho",
                     "feller", "rmse_volpts", "rmse_shortest", "rmse_longest",
                     "n_basin", "n_starts"]].round(4))
        print("\n  Parameter dispersion across starts within 1% of the best objective")
        print("  (the honest confidence statement, since kappa and xi are weakly identified):")
        _show(calib[["kappa_relspread", "xi_relspread", "rho_relspread",
                     "v0_relspread", "theta_relspread"]].median().to_frame("median_rel_spread").T.round(4))
    if len(per_mat):
        print("\n  RMSE by maturity, pooled across dates (pre-registered: shortest is worst):")
        pm = per_mat.copy()
        pm["bucket"] = pd.cut(pm["dte"], list(cfg.TENOR_BUCKETS),
                              labels=["5-10d", "10-21d", "21-45d", "45-90d", "90d+"])
        _show(pm.groupby("bucket", observed=True).agg(
            n=("rmse_volpts", "size"), median_rmse=("rmse_volpts", "median"),
            median_bias=("bias_volpts", "median")).reset_index().round(3))

    # ---- figures ----------------------------------------------------------
    _banner("GATE 3.7  FIGURES")
    for p in (plots.g3a_cos_convergence(conv),
              plots.g3b_mc_vs_cos(cmp_, F),
              plots.g3c_dt_bias(dtb),
              plots.g3d_heston_smiles(quotes, fw, calib, dates)):
        if p is not None:
            print(f"  wrote {p.relative_to(cfg.ROOT)}")

    checks = val.gate3(cosval, conv, bst, hst, dtb, calib)
    val.print_gate(checks, 3, "pricing engines and cross-validation")
    val.save(checks, 3)

    conv.to_csv(cfg.RESULTS / "gate3_cos_convergence.csv", index=False)
    cmp_.to_csv(cfg.RESULTS / "gate3_cos_vs_mc.csv", index=False)
    dtb.to_csv(cfg.RESULTS / "gate3_dt_bias.csv", index=False)
    calib.to_csv(cfg.RESULTS / "gate3_heston_calib.csv", index=False)
    if len(per_mat):
        per_mat.to_csv(cfg.RESULTS / "gate3_heston_per_maturity.csv", index=False)
    print(f"\ntotal {time.time()-t0:.0f}s")
    return {"cosval": cosval, "conv": conv, "bsmmc": bst, "hmc": hst,
            "dtbias": dtb, "calib": calib, "per_mat": per_mat, "checks": checks}


def run_gate4() -> dict:
    """Greeks, residual diagnostics, and the results fact sheet."""
    import pickle

    from . import greeks as gk
    from . import heston as H
    from . import plots
    from . import surface as surf_mod

    t0 = time.time()
    quotes = pd.read_csv(cfg.PROCESSED / "quotes.csv.gz", parse_dates=["trade_date", "expiry"])
    fw = pd.read_csv(cfg.RESULTS / "gate1_forwards.csv", parse_dates=["trade_date", "expiry"])
    fw = fw[fw["status"] != "REJECT"]
    with open(cfg.PROCESSED / "svi_params.pkl", "rb") as fh:
        params = pickle.load(fh)

    _banner("GATE 4.1  BLACK-76 GREEKS: CLOSED FORM vs CENTRAL DIFFERENCE")
    ga = gk.bsm_agreement()
    _show(ga.groupby("greek").agg(
        cells=("n_compared", "sum"), excluded=("n_excluded", "sum"),
        max_rel_err=("max_rel_err", "max"),
        median_rel_err=("median_rel_err", "median")).reset_index())
    print("\n  Cells are excluded where the Greek itself is negligible: a central difference")
    print("  cannot validate a formula when the two bumped prices agree to sixteen")
    print("  significant figures. The exclusion count is reported so it is not silent.")

    _banner("GATE 4.2  HESTON GREEKS BY FINITE DIFFERENCE ON THE COS PRICER")
    calib = pd.read_csv(cfg.RESULTS / "gate3_heston_calib.csv", parse_dates=["trade_date"])
    hg = pd.DataFrame()
    if len(calib):
        c = calib.iloc[-1]
        p = H.HestonParams(c["v0"], c["kappa"], c["theta"], c["xi"], c["rho"])
        F = 24000.0
        K = F * np.exp(np.linspace(-0.15, 0.15, 25))
        hg = gk.heston_vs_bsm_delta(F, K, 0.10, 0.9935, p)
        print(f"  calibrated params: v0={c['v0']:.4f} kappa={c['kappa']:.3f} "
              f"theta={c['theta']:.4f} xi={c['xi']:.3f} rho={c['rho']:.3f}")
        print(f"  put delta range   : [{hg['delta'].min():.4f}, {hg['delta'].max():.4f}]")
        print(f"  gamma minimum     : {hg['gamma'].min():.3e}  (negative would mean a "
              "negative density)")
        print(f"  max |Heston delta - Black-76 delta at the same IV| : "
              f"{hg['delta_gap'].abs().max():.4f}")
        print("  The gap is the smile's contribution to delta, not an error.")

    _banner("GATE 4.3  MODEL vs MARKET IV RESIDUALS")
    svi_b = surf_mod.residual_buckets(quotes, params, fw)
    svi_b["model"] = "SVI"
    resid_cmp = svi_b
    _show(svi_b.round(3))

    _banner("GATE 4.4  FIGURES")
    for p in (plots.g4a_greeks(hg), plots.g4b_residual_terms(quotes, params, fw)):
        if p is not None:
            print(f"  wrote {p.relative_to(cfg.ROOT)}")

    checks = val.gate4(ga, hg, resid_cmp)
    val.print_gate(checks, 4, "Greeks and diagnostics")
    val.save(checks, 4)

    ga.to_csv(cfg.RESULTS / "gate4_greeks_agreement.csv", index=False)
    if len(hg):
        hg.to_csv(cfg.RESULTS / "gate4_heston_greeks.csv", index=False)
    resid_cmp.to_csv(cfg.RESULTS / "gate4_residuals.csv", index=False)

    # ---- the fact sheet ---------------------------------------------------
    _banner("RESULTS SUMMARY  (every number below traces to a check id)")
    allc = []
    for g in (1, 2, 3, 4):
        f = cfg.RESULTS / f"gate{g}_checks.csv"
        if f.exists():
            d = pd.read_csv(f)
            d["gate"] = g
            allc.append(d)
    summary = pd.concat(allc, ignore_index=True) if allc else pd.DataFrame()
    if len(summary):
        summary.to_csv(cfg.RESULTS / "results_summary.csv", index=False)
        tot = summary["status"].value_counts()
        print("  " + "  ".join(f"{int(tot.get(s,0))} {s}" for s in
                               ("PASS", "WARN", "REPORT", "FAIL")))
        print(f"  wrote {(cfg.RESULTS / 'results_summary.csv').relative_to(cfg.ROOT)} "
              f"({len(summary)} checks across 4 gates)")
        if (summary["status"] == "FAIL").any():
            print("\n  OUTSTANDING FAILURES:")
            _show(summary[summary["status"] == "FAIL"][
                ["gate", "id", "description", "value", "op", "threshold"]])
    print(f"\ntotal {time.time()-t0:.0f}s")
    return {"greeks": ga, "heston_greeks": hg, "residuals": resid_cmp,
            "checks": checks, "summary": summary}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=int, default=1)
    ap.add_argument("--quick", action="store_true",
                    help="skip the rate-invariance sweep")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse cached fits/calibrations and only re-adjudicate")
    a = ap.parse_args()
    if a.gate == 1:
        run_gate1(quick=a.quick)
    elif a.gate == 2:
        run_gate2(reuse_fits=a.reuse)
    elif a.gate == 3:
        run_gate3(reuse_calib=a.reuse)
    elif a.gate == 4:
        run_gate4()
    else:
        raise SystemExit(f"gate {a.gate} not implemented yet")
