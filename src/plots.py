"""Figures for the gate reviews and the README.

Design notes
------------
Light mode only, committed deliberately: these render to PNG for a README, so
there is no viewer theme to respond to. Colours are the validated categorical
slots (blue / orange / aqua), which clear the all-pairs CVD and normal-vision
separation floors on this surface. Identity is never carried by colour alone --
kept-versus-dropped is also filled-versus-hollow, and every panel is titled.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import bsm
from . import config as cfg

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
S1 = "#2a78d6"   # blue   - kept / primary
S2 = "#eb6834"   # orange - reference
S3 = "#1baf7a"   # aqua   - third series (labelled directly; sub-3:1 on surface)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 9,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _style(ax) -> None:
    ax.grid(True, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def g1a_liquidity(chain_filt: pd.DataFrame, forwards: pd.DataFrame,
                  path=None, n_expiries: int = 3):
    """The chart that carries the liquidity argument.

    Every listed strike's implied vol against log-moneyness, with the strikes the
    filter dropped shown hollow in grey. The dropped points are the exchange's
    theoretical settlement marks for contracts that never traded; they trace a
    shape that is smooth but is not a market. Fitting them would recover NSE's
    model rather than the market's prices.
    """
    path = path or cfg.RESULTS / "g1a_liquidity_filter.png"
    fw = forwards[forwards["status"] != "REJECT"].set_index("slice_id")
    date = chain_filt["trade_date"].max()
    day = chain_filt[chain_filt["trade_date"] == date]

    syms = [s for s in cfg.SYMBOLS if s in set(day["symbol"])]
    fig, axes = plt.subplots(len(syms), n_expiries,
                             figsize=(4.0 * n_expiries, 3.4 * len(syms)), squeeze=False)

    for r, sym in enumerate(syms):
        sub = day[day["symbol"] == sym]
        sids = [s for s in sub["slice_id"].unique() if s in fw.index]
        sids = sorted(sids, key=lambda s: fw.loc[s, "dte"])[:n_expiries]
        for c in range(n_expiries):
            ax = axes[r][c]
            _style(ax)
            if c >= len(sids):
                ax.set_visible(False)
                continue
            sid = sids[c]
            rec = fw.loc[sid]
            F, D, T = float(rec["F"]), float(rec["D"]), float(rec["T"])
            g = sub[sub["slice_id"] == sid].copy()
            g["k"] = np.log(g["strike"] / F)
            iv, st = bsm.implied_vol(g["settle"].to_numpy(float), F,
                                     g["strike"].to_numpy(float), T, D, g["cp"].to_numpy())
            g["iv"] = np.where(st <= 1, iv * 100, np.nan)
            g = g[np.isfinite(g["iv"]) & (g["iv"] < 100)]

            drop = g[~g["liq_pass"]]
            keep = g[g["liq_pass"]]
            ax.scatter(drop["k"], drop["iv"], s=26, facecolors="none",
                       edgecolors=MUTED, linewidths=0.9, zorder=2,
                       label=f"dropped ({len(drop)})")
            ax.scatter(keep["k"], keep["iv"], s=26, c=S1, zorder=3,
                       edgecolors=SURFACE, linewidths=0.5, label=f"kept ({len(keep)})")

            ax.set_title(f"{sym}  {pd.Timestamp(rec['expiry']):%d %b}  ({int(rec['dte'])}d)",
                         fontsize=9.5, pad=6)
            ax.set_xlim(-0.32, 0.32)
            if r == len(syms) - 1:
                ax.set_xlabel("log-moneyness  k = ln(K/F)")
            if c == 0:
                ax.set_ylabel("implied volatility (%)")
            ax.legend(loc="upper right", fontsize=7.5, labelcolor=INK2,
                      handletextpad=0.4, borderaxespad=0.3)

    fig.suptitle(f"Settlement marks vs traded strikes  -  {pd.Timestamp(date):%d %b %Y}",
                 fontsize=11.5, color=INK, y=0.995)
    fig.text(0.5, 0.012,
             "Hollow grey: the strike carries a published settlement price but failed the liquidity filter "
             "(no volume, no open interest, or a mark far from where it last traded).",
             ha="center", fontsize=8, color=INK2)
    fig.text(0.5, -0.004,
             "The grey points trace smooth dense arcs because they are the exchange's theoretical marks, not trades. "
             "They split into two branches because each strike is plotted twice, once per option type, "
             "and the in-the-money leg's stale mark does not agree with the out-of-the-money leg.",
             ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=[0, 0.045, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g1b_synthetic_forwards(chain_filt: pd.DataFrame, forwards: pd.DataFrame, path=None):
    """Per-strike synthetic forwards, the fitted forward, and the listed future.

    F_j = K_j + (C_j - P_j)/D is one forward estimate per paired strike. Their
    spread is the honest measure of how well parity holds on this data; the
    fitted forward and, where one exists, the futures settlement price are drawn
    for reference.
    """
    from . import forwards as fwdmod
    path = path or cfg.RESULTS / "g1b_synthetic_forwards.png"
    fw = forwards[forwards["status"] != "REJECT"]
    date = chain_filt["trade_date"].max()
    fw = fw[fw["trade_date"] == date]
    fw = fw[np.isfinite(fw["F_fut"])] if np.isfinite(fw["F_fut"]).any() else fw
    fw = fw.head(4)

    n = len(fw)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 3.5), squeeze=False)
    for i, (_, rec) in enumerate(fw.iterrows()):
        ax = axes[0][i]
        _style(ax)
        g = chain_filt[chain_filt["slice_id"] == rec["slice_id"]]
        pairs = fwdmod.pair_slice(g)
        psf = fwdmod.per_strike_forwards(pairs, float(rec["D"]))
        k = np.log(psf["strike"] / rec["F"])
        ax.scatter(k, psf["F_j"], s=30, c=S1, edgecolors=SURFACE, linewidths=0.5,
                   zorder=3, label=f"per-strike F$_j$ (n={len(psf)})")
        ax.axhline(rec["F"], color=INK, lw=1.4, zorder=4,
                   label=f"fitted F = {rec['F']:,.1f}")
        if np.isfinite(rec["F_fut"]):
            ax.axhline(rec["F_fut"], color=S2, lw=1.4, ls="--", zorder=4,
                       label=f"future = {rec['F_fut']:,.1f}  ({rec['F_vs_fut_bps']:+.1f} bps)")
        ax.set_title(f"{rec['symbol']}  {pd.Timestamp(rec['expiry']):%d %b}  ({int(rec['dte'])}d)",
                     fontsize=9.5, pad=6)
        ax.set_xlabel("log-moneyness  k")
        if i == 0:
            ax.set_ylabel("synthetic forward")
        ax.legend(fontsize=7.5, labelcolor=INK2, loc="best")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)

    fig.suptitle(f"Put-call parity forward recovery  -  {pd.Timestamp(date):%d %b %Y}",
                 fontsize=11.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g1c_rate_identification(forwards: pd.DataFrame, pooled: tuple | None = None, path=None):
    """Why the per-expiry rate is reported but not used.

    Each slice's 95% confidence interval for the parity-implied rate, against
    days to expiry. The interval scales like 1/T, so short-dated expiries carry
    essentially no rate information at all -- which is a property of the data,
    not of the estimator.
    """
    path = path or cfg.RESULTS / "g1c_rate_identification.png"
    ok = forwards[(forwards["status"] != "REJECT") & np.isfinite(forwards["r_ci_lo"])].copy()
    ok["half"] = 100 * (ok["r_ci_hi"] - ok["r_ci_lo"]) / 2

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))

    ax = axes[0]
    _style(ax)
    ax.scatter(ok["dte"], ok["half"], s=22, c=S1, alpha=0.55,
               edgecolors="none", zorder=3, label=f"slice ({len(ok)})")
    ax.axhline(100 * cfg.R_IDENTIFIED_CI_HALFWIDTH, color=S2, lw=1.4, ls="--", zorder=4,
               label=f"identified below {100*cfg.R_IDENTIFIED_CI_HALFWIDTH:.0f}%")
    ax.set_yscale("log")
    ax.set_xlabel("days to expiry")
    ax.set_ylabel("95% CI half-width for r  (%)")
    ax.set_title("Per-expiry rate: confidence interval vs maturity", fontsize=9.5, pad=6)
    ax.legend(fontsize=8, labelcolor=INK2)

    ax = axes[1]
    _style(ax)
    ax.scatter(ok["dte"], 100 * ok["r_hat"], s=22, c=S1, alpha=0.55,
               edgecolors="none", zorder=3, label=f"point estimate ({len(ok)})")
    ax.axhline(100 * cfg.R_REF, color=INK, lw=1.3, zorder=5,
               label=f"r assumed for discounting = {100*cfg.R_REF:.2f}%")
    ax.set_ylim(-100, 100)
    ax.set_xlabel("days to expiry")
    ax.set_ylabel("implied rate  (%)")
    ax.set_title("Point estimates settle down only past ~100 days", fontsize=9.5, pad=6)
    ax.legend(fontsize=8, labelcolor=INK2, loc="lower right")

    fig.suptitle("The rate is not identified per expiry; the forward is", fontsize=11.5, color=INK)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g2a_smiles(quotes, svi_params, forwards, ssvi_fits=None, path=None, n_max=6):
    """Market vols with the fitted SVI slice, and SSVI where it succeeded."""
    path = path or cfg.RESULTS / "g2a_smiles.png"
    fw = forwards.set_index("slice_id")
    date = quotes["trade_date"].max()
    day = quotes[quotes["trade_date"] == date]
    sids = [s for s in day["slice_id"].unique() if s in svi_params and s in fw.index]
    sids = sorted(sids, key=lambda s: (fw.loc[s, "symbol"], fw.loc[s, "dte"]))[:n_max]
    ncol = 3
    nrow = int(np.ceil(len(sids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.3 * nrow), squeeze=False)

    ssvi_map = {}
    if ssvi_fits:
        for (d, sym), (p, sl, info, cert) in ssvi_fits.items():
            if d == date:
                for j, s in enumerate(sl):
                    ssvi_map[s["slice_id"]] = (p, j)

    for i, sid in enumerate(sids):
        ax = axes[i // ncol][i % ncol]
        _style(ax)
        rec = fw.loc[sid]
        g = day[day["slice_id"] == sid]
        T = float(rec["T"])
        kk = np.linspace(g["k"].min() - 0.02, g["k"].max() + 0.02, 200)
        ax.scatter(g["k"], g["iv"] * 100, s=26, c=MUTED, alpha=0.75,
                   edgecolors="none", zorder=3, label=f"market ({len(g)})")
        p = svi_params[sid]
        ax.plot(kk, p.iv(kk, T) * 100, color=S1, lw=1.8, zorder=4, label="SVI")
        if sid in ssvi_map:
            sp, j = ssvi_map[sid]
            ax.plot(kk, np.sqrt(np.maximum(sp.w(kk, sp.thetas[j]), 0) / T) * 100,
                    color=S2, lw=1.6, ls="--", zorder=5, label="SSVI")
        ax.set_title(f"{rec['symbol']}  {pd.Timestamp(rec['expiry']):%d %b}  ({int(rec['dte'])}d)",
                     fontsize=9.5, pad=6)
        if i % ncol == 0:
            ax.set_ylabel("implied volatility (%)")
        if i // ncol == nrow - 1:
            ax.set_xlabel("log-moneyness  k")
        ax.legend(fontsize=7.5, labelcolor=INK2)
    for j in range(len(sids), nrow * ncol):
        axes[j // ncol][j % ncol].set_visible(False)
    fig.suptitle(f"Fitted smiles  -  {pd.Timestamp(date):%d %b %Y}", fontsize=11.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g2b_calendar(svi_params, forwards, path=None):
    """Total variance against maturity at fixed moneyness: calendar arbitrage, visually.

    Every line must be non-decreasing left to right. A crossing is a calendar
    arbitrage, readable without any test.
    """
    path = path or cfg.RESULTS / "g2b_calendar.png"
    fw = forwards.set_index("slice_id")
    date = fw["trade_date"].max()
    syms = sorted(fw[fw["trade_date"] == date]["symbol"].unique())
    fig, axes = plt.subplots(1, len(syms), figsize=(5.2 * len(syms), 3.8), squeeze=False)
    ks = [-0.10, -0.05, 0.0, 0.05, 0.10]
    cols = [S1, S2, S3, "#4a3aa7", "#e34948"]
    for a, sym in enumerate(syms):
        ax = axes[0][a]
        _style(ax)
        sids = [s for s in fw.index[(fw["trade_date"] == date) & (fw["symbol"] == sym)]
                if s in svi_params]
        sids = sorted(sids, key=lambda s: fw.loc[s, "T"])
        Ts = [float(fw.loc[s, "T"]) for s in sids]
        for kv, c in zip(ks, cols):
            ws = [float(svi_params[s].w(kv)) for s in sids]
            ax.plot(Ts, ws, "o-", color=c, lw=1.6, ms=5, zorder=3, label=f"k = {kv:+.2f}")
        ax.set_xlabel("maturity T (years)")
        if a == 0:
            ax.set_ylabel(r"total variance  w = $\sigma^2 T$")
        ax.set_title(f"{sym}", fontsize=9.5, pad=6)
        ax.legend(fontsize=7.5, labelcolor=INK2)
    fig.suptitle(f"Calendar condition: total variance must rise with maturity  -  "
                 f"{pd.Timestamp(date):%d %b %Y}", fontsize=11, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g2c_surface(surf, path=None, symbol=""):
    """The surface itself, plus the risk-neutral densities it implies."""
    path = path or cfg.RESULTS / "g2c_surface.png"
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    Ts = surf.Ts
    # Confined to the moneyness every maturity actually covers. Drawing the full
    # strike range of the longest slice would extrapolate the shortest one far
    # past its quotes, where SVI's wings rise steeply -- a picture of the
    # parameterisation, not of the market.
    k_lo = surf.meta.get("k_lo", -0.10)
    k_hi = surf.meta.get("k_hi", 0.10)
    kk = np.linspace(k_lo, k_hi, 80)
    Tg = np.linspace(Ts[0], Ts[-1], 60)
    K, TT = np.meshgrid(kk, Tg)
    Z = np.array([surf.iv(kk, t) * 100 for t in Tg])

    fig = plt.figure(figsize=(12.5, 4.4))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(K, TT, Z, cmap="Blues_r", linewidth=0.2, edgecolor=SURFACE,
                    rstride=2, cstride=2, alpha=0.95)
    ax.set_xlabel("k", labelpad=2)
    ax.set_ylabel("T", labelpad=2)
    ax.set_zlabel("IV (%)", labelpad=2)
    ax.set_title(f"{symbol} implied volatility surface\n"
                 "(over the moneyness all maturities quote)", fontsize=9, pad=0)
    ax.view_init(elev=22, azim=-128)
    ax.xaxis.pane.set_facecolor(SURFACE)
    ax.yaxis.pane.set_facecolor(SURFACE)
    ax.zaxis.pane.set_facecolor(SURFACE)
    ax.tick_params(labelsize=7)

    ax2 = fig.add_subplot(1, 2, 2)
    _style(ax2)
    cols = [S1, S2, S3, "#4a3aa7", "#e34948", MUTED]
    kd = np.linspace(-0.25, 0.25, 400)
    for i, T in enumerate(Ts[:6]):
        ax2.plot(kd, surf.slices[T].density(kd), color=cols[i % len(cols)], lw=1.6,
                 zorder=3, label=f"T = {T:.3f}")
    ax2.axhline(0, color=AXIS, lw=1.0, zorder=2)
    ax2.set_xlabel("log-moneyness  k")
    ax2.set_ylabel("risk-neutral density  p(k)")
    ax2.set_title("Implied densities (non-negative <=> no butterfly arbitrage)",
                  fontsize=9.5, pad=6)
    ax2.legend(fontsize=7.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g2d_residuals(buckets, path=None):
    """Fit error by moneyness and tenor: bias on the left, RMSE on the right."""
    path = path or cfg.RESULTS / "g2d_residuals.png"
    piv_b = buckets.pivot(index="tenor", columns="mny", values="bias")
    piv_r = buckets.pivot(index="tenor", columns="mny", values="rmse")
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 3.6))
    for ax, piv, title, cmap, ctr in (
            (axes[0], piv_b, "Bias  (model - market, vol points)", "RdBu_r", True),
            (axes[1], piv_r, "RMSE  (vol points)", "Blues", False)):
        v = piv.to_numpy(float)
        lim = np.nanmax(np.abs(v)) if ctr else None
        im = ax.imshow(v, cmap=cmap, aspect="auto",
                       vmin=-lim if ctr else 0, vmax=lim if ctr else np.nanmax(v))
        ax.set_xticks(range(piv.shape[1]))
        ax.set_xticklabels([str(c) for c in piv.columns], fontsize=7, rotation=30, ha="right")
        ax.set_yticks(range(piv.shape[0]))
        ax.set_yticklabels([str(i) for i in piv.index], fontsize=8)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.grid(False)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if np.isfinite(v[i, j]):
                    ax.text(j, i, f"{v[i,j]:.2f}", ha="center", va="center",
                            fontsize=7, color=INK)
        fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
    axes[0].set_ylabel("tenor")
    fig.suptitle("SVI fit error by moneyness and tenor", fontsize=11, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g3a_cos_convergence(conv, path=None):
    """COS accuracy against the number of terms and the truncation width."""
    path = path or cfg.RESULTS / "g3a_cos_convergence.png"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, axis, xlabel, col in ((axes[0], "N", "number of cosine terms  N", S1),
                                  (axes[1], "L", "truncation width  L", S2)):
        _style(ax)
        d = conv[conv["axis"] == axis]
        y = np.maximum(d["max_abs_err"].to_numpy(float), 1e-18)
        ax.plot(d["value"], y, "o-", color=col, lw=1.8, ms=6, zorder=3)
        ax.set_yscale("log")
        if axis == "N":
            ax.set_xscale("log", base=2)
            ax.axvline(cfg.COS_N, color=INK, lw=1.2, ls="--", zorder=4,
                       label=f"chosen N = {cfg.COS_N}")
        else:
            ax.axvline(cfg.COS_L, color=INK, lw=1.2, ls="--", zorder=4,
                       label=f"chosen L = {cfg.COS_L:g}")
        ax.axhline(1e-10, color=MUTED, lw=1.0, ls=":", zorder=2, label="1e-10")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("max abs price error")
        ax.legend(fontsize=8, labelcolor=INK2)
    axes[0].set_title("Series truncation: error falls geometrically in N", fontsize=9.5, pad=6)
    axes[1].set_title("Domain truncation: flat in L means the range is wide enough",
                      fontsize=9.5, pad=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g3b_mc_vs_cos(cmp_df, F, path=None):
    """COS against Monte Carlo, with the MC error bars that make the claim meaningful."""
    path = path or cfg.RESULTS / "g3b_mc_vs_cos.png"
    d = cmp_df.copy()
    k = np.log(d["K"] / F)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))

    ax = axes[0]
    _style(ax)
    ax.errorbar(k, d["diff_bps"], yerr=1.96 * d["se_bps"], fmt="o", color=S1,
                ecolor=MUTED, elinewidth=1.2, capsize=3, ms=5, zorder=3,
                label="COS - MC, with 95% MC interval")
    ax.axhline(0, color=INK, lw=1.2, zorder=4)
    ax.set_xlabel("log-moneyness  k")
    ax.set_ylabel("price difference (bps of F)")
    ax.set_title("Differences sit inside Monte Carlo error", fontsize=9.5, pad=6)
    ax.legend(fontsize=8, labelcolor=INK2)

    ax = axes[1]
    _style(ax)
    ax.scatter(k, d["z"], s=32, c=S1, zorder=3, edgecolors=SURFACE, linewidths=0.5)
    for lv in (-1.96, 1.96):
        ax.axhline(lv, color=S2, lw=1.2, ls="--", zorder=4)
    ax.axhline(0, color=INK, lw=1.0, zorder=4)
    ax.set_ylim(-4, 4)
    ax.set_xlabel("log-moneyness  k")
    ax.set_ylabel("z = (COS - MC) / SE")
    ax.set_title("Standardised: |z| < 1.96 for 95% of contracts if both are right",
                 fontsize=9.5, pad=6)
    fig.suptitle("Cross-engine agreement, stated against Monte Carlo standard error",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g3c_dt_bias(dtb, path=None):
    """Euler discretisation bias against step size, beside the MC noise floor."""
    path = path or cfg.RESULTS / "g3c_dt_bias.png"
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    _style(ax)
    ax.plot(dtb["dt"], dtb["median_abs_bias_bps"], "o-", color=S1, lw=1.8, ms=6,
            zorder=4, label="median |COS - MC| (bias)")
    ax.plot(dtb["dt"], dtb["median_se_bps"], "s--", color=MUTED, lw=1.5, ms=5,
            zorder=3, label="median MC standard error")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("time step  dt (years)")
    ax.set_ylabel("bps of forward")
    ax.set_title("Full-truncation Euler: bias measured, not assumed", fontsize=10, pad=6)
    ax.legend(fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g3d_heston_smiles(quotes, forwards, calib, dates, path=None):
    """Calibrated Heston against the market smile, maturity by maturity."""
    if calib is None or not len(calib):
        return None
    from .heston import HestonParams
    from .heston_calib import slices_from_quotes
    path = path or cfg.RESULTS / "g3d_heston_smiles.png"

    c = calib.iloc[-1]
    d = c["trade_date"]
    sl = slices_from_quotes(quotes, forwards, d, cfg.PRIMARY_SYMBOL)
    if not sl:
        return None
    p = HestonParams(c["v0"], c["kappa"], c["theta"], c["xi"], c["rho"])
    from . import bsm as bsm_mod
    from .cos import cos_price_heston

    n = min(len(sl), 4)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 3.5), squeeze=False)
    for i in range(n):
        s = sl[i]
        ax = axes[0][i]
        _style(ax)
        kk = np.log(s["K"] / s["F"])
        ax.scatter(kk, s["iv"] * 100, s=26, c=MUTED, alpha=0.8, edgecolors="none",
                   zorder=3, label="market")
        Kg = s["F"] * np.exp(np.linspace(kk.min(), kk.max(), 60))
        px = cos_price_heston(s["F"], Kg, s["T"], s["D"], "PE", p)
        iv, st = bsm_mod.implied_vol(px, s["F"], Kg, s["T"], s["D"], "PE", bound_eps=0.0)
        ax.plot(np.log(Kg / s["F"]), iv * 100, color=S1, lw=1.8, zorder=4, label="Heston")
        ax.set_title(f"{int(s['dte'])}d", fontsize=9.5, pad=6)
        ax.set_xlabel("log-moneyness  k")
        if i == 0:
            ax.set_ylabel("implied volatility (%)")
        ax.legend(fontsize=8, labelcolor=INK2)
    fig.suptitle(f"Heston calibrated to the surface  -  {cfg.PRIMARY_SYMBOL}, "
                 f"{pd.Timestamp(d):%d %b %Y}   "
                 f"(v0={c['v0']:.3f}, kappa={c['kappa']:.2f}, theta={c['theta']:.3f}, "
                 f"xi={c['xi']:.2f}, rho={c['rho']:.2f})", fontsize=10.5, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g4a_greeks(hg, path=None):
    """Heston delta and gamma from the COS pricer, beside Black-76 delta."""
    if hg is None or not len(hg):
        return None
    path = path or cfg.RESULTS / "g4a_greeks.png"
    F = float(hg["K"].iloc[len(hg) // 2])
    k = np.log(hg["K"] / F)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for ax, col, lab, c in ((axes[0], "delta", "put delta", S1),
                            (axes[1], "gamma", "gamma", S1),
                            (axes[2], "dV_dv0", r"$\partial V/\partial v_0$", S1)):
        _style(ax)
        ax.plot(k, hg[col], "-", color=c, lw=1.9, zorder=3, label="Heston (FD on COS)")
        if col == "delta":
            ax.plot(k, hg["bsm_delta"], "--", color=S2, lw=1.6, zorder=4,
                    label="Black-76 at the same IV")
            ax.legend(fontsize=8, labelcolor=INK2)
        ax.axhline(0, color=AXIS, lw=1.0, zorder=2)
        ax.set_xlabel("log-moneyness  k")
        ax.set_ylabel(lab)
    fig.suptitle("Heston Greeks by central difference on the COS pricer",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def g4b_residual_terms(quotes, params, forwards, path=None):
    """Model-minus-market residual against moneyness, split by tenor bucket."""
    path = path or cfg.RESULTS / "g4b_residuals.png"
    fw = forwards.set_index("slice_id")
    recs = []
    for sid, g in quotes.groupby("slice_id", sort=False):
        if sid not in params or sid not in fw.index:
            continue
        T = float(fw.loc[sid, "T"])
        model = params[sid].iv(g["k"].to_numpy(float), T)
        recs.append(pd.DataFrame({"k": g["k"].values, "dte": g["dte"].values,
                                  "resid": (model - g["iv"].to_numpy(float)) * 100}))
    if not recs:
        return None
    r = pd.concat(recs, ignore_index=True)
    r["bucket"] = pd.cut(r["dte"], list(cfg.TENOR_BUCKETS),
                         labels=["5-10d", "10-21d", "21-45d", "45-90d", "90d+"])
    buckets = [b for b in r["bucket"].cat.categories if (r["bucket"] == b).any()]
    fig, axes = plt.subplots(1, len(buckets), figsize=(2.7 * len(buckets), 3.4),
                             squeeze=False, sharey=True)
    for i, b in enumerate(buckets):
        ax = axes[0][i]
        _style(ax)
        d = r[r["bucket"] == b]
        ax.scatter(d["k"], d["resid"], s=5, c=S1, alpha=0.22, edgecolors="none", zorder=3)
        ax.axhline(0, color=INK, lw=1.1, zorder=4)
        ax.set_title(f"{b}  (n={len(d):,})", fontsize=9, pad=5)
        ax.set_xlabel("k")
        ax.set_xlim(-0.25, 0.20)
        if i == 0:
            ax.set_ylabel("SVI - market (vol points)")
    axes[0][0].set_ylim(-1.5, 1.5)
    fig.suptitle("Fit residuals across the term structure", fontsize=11, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
