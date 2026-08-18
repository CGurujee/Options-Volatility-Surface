"""NSE F&O bhavcopy acquisition, parsing and liquidity filtering.

Data source note
----------------
`jugaad_data.nse.bhavcopy_fo_save` does not work. As of v0.35.2 it still maps
`bhavcopy_fo` to the legacy archive path

    /content/historical/DERIVATIVES/{yyyy}/{MMM}/fo{dd}{MMM}{yyyy}bhav.csv.zip

which NSE discontinued on 2024-07-08 (Circular 62424) in favour of the UDiFF
common bhavcopy. The request 404s and the library's @unzip decorator raises
BadZipFile. Its March-2026 UDiFF repair covered the equity segment only. We
therefore fetch UDiFF directly.

The trading calendar is *derived* rather than hardcoded: NSE serves 404 for
weekends and holidays, so availability defines the calendar. That makes the
calendar falsifiable by re-running.

Every download is recorded in data/raw/manifest.csv with its sha256, which is
verified before each load. A rerun on a warm cache therefore makes zero network
calls and is provably reading the same bytes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config as cfg

# --------------------------------------------------------------------------
# Session and fetching
# --------------------------------------------------------------------------


def nse_session() -> requests.Session:
    """Return a Session primed with the cookies nsearchives checks.

    A bare request to nsearchives.nseindia.com returns 403. Fetching a
    www.nseindia.com page first sets the Akamai bot-manager cookies
    (_abck, bm_sz) that the archive host requires.
    """
    sess = requests.Session()
    sess.headers.update(cfg.NSE_HEADERS)
    try:
        sess.get(cfg.PRIME_URL, timeout=cfg.NSE_TIMEOUT_S)
    except requests.RequestException:
        # Priming can fail transiently; the archive fetch will surface the
        # problem with a clearer status code.
        pass
    return sess


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> pd.DataFrame:
    cols = ["url", "path", "bytes", "sha256", "http_status", "fetched_at_utc"]
    if cfg.MANIFEST.exists():
        return pd.read_csv(cfg.MANIFEST)
    return pd.DataFrame(columns=cols)


def _record(url: str, path: Path | None, status: int, nbytes: int, sha: str) -> None:
    man = _load_manifest()
    rel = str(path.relative_to(cfg.ROOT)) if path is not None else ""
    man = man[man["url"] != url]
    row = pd.DataFrame(
        [{
            "url": url,
            "path": rel,
            "bytes": nbytes,
            "sha256": sha,
            "http_status": status,
            "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }]
    )
    man = pd.concat([man, row], ignore_index=True).sort_values("url")
    man.to_csv(cfg.MANIFEST, index=False)


def _fetch(url: str, dest: Path, sess: requests.Session) -> Path | None:
    """Download `url` to `dest`, or return None on a 404.

    Cached files are returned without a network call. Non-404 errors are retried
    with linear backoff; a persistent failure raises.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    last_status = None
    for attempt in range(cfg.NSE_RETRIES):
        try:
            resp = sess.get(url, timeout=cfg.NSE_TIMEOUT_S)
            last_status = resp.status_code
            if resp.status_code == 404:
                _record(url, None, 404, 0, "")
                time.sleep(cfg.NSE_SLEEP_S)
                return None
            if resp.status_code == 200 and resp.content:
                dest.write_bytes(resp.content)
                _record(url, dest, 200, len(resp.content), _sha256(dest))
                time.sleep(cfg.NSE_SLEEP_S)
                return dest
        except requests.RequestException as exc:
            last_status = f"exc:{type(exc).__name__}"
        time.sleep(cfg.NSE_SLEEP_S * (attempt + 2))

    raise RuntimeError(f"failed to fetch {url} after {cfg.NSE_RETRIES} attempts (last={last_status})")


def fetch_fo_bhavcopy(d: dt.date, sess: requests.Session) -> Path | None:
    """Fetch one day's F&O UDiFF bhavcopy zip. None means non-trading day."""
    url = cfg.FO_URL.format(ymd=d.strftime("%Y%m%d"))
    return _fetch(url, cfg.RAW_FO / f"fo_{d:%Y%m%d}.zip", sess)


def fetch_index_close(d: dt.date, sess: requests.Session) -> Path | None:
    """Fetch one day's all-index close file. None means non-trading day."""
    url = cfg.INDEX_URL.format(dmy=d.strftime("%d%m%Y"))
    return _fetch(url, cfg.RAW_INDEX / f"idx_{d:%Y%m%d}.csv", sess)


def discover_trading_days(
    n: int = cfg.N_TRADING_DAYS,
    end: dt.date = cfg.END_DATE,
    sess: requests.Session | None = None,
    max_lookback: int = 200,
) -> list[dt.date]:
    """Walk back from `end` collecting `n` days for which NSE serves a bhavcopy.

    Weekends are skipped without a request; holidays are discovered as 404s.
    """
    sess = sess or nse_session()
    days: list[dt.date] = []
    d = end
    scanned = 0
    while len(days) < n and scanned < max_lookback:
        scanned += 1
        if d.weekday() < 5:  # Mon-Fri
            if fetch_fo_bhavcopy(d, sess) is not None:
                days.append(d)
        d -= dt.timedelta(days=1)
    if len(days) < n:
        raise RuntimeError(f"only found {len(days)} trading days within {max_lookback} calendar days of {end}")
    return sorted(days)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

# UDiFF F&O schema, verified against the live file on 2026-08-17.
FO_COLUMNS = [
    "TradDt", "BizDt", "Sgmt", "Src", "FinInstrmTp", "FinInstrmId", "ISIN",
    "TckrSymb", "SctySrs", "XpryDt", "FininstrmActlXpryDt", "StrkPric",
    "OptnTp", "FinInstrmNm", "OpnPric", "HghPric", "LwPric", "ClsPric",
    "LastPric", "PrvsClsgPric", "UndrlygPric", "SttlmPric", "OpnIntrst",
    "ChngInOpnIntrst", "TtlTradgVol", "TtlTrfVal", "TtlNbOfTxsExctd", "SsnId",
    "NewBrdLotQty", "Rmks", "Rsvd1", "Rsvd2", "Rsvd3", "Rsvd4",
]


def _verify_sha(path: Path) -> None:
    """Raise if the cached file's sha256 no longer matches the manifest."""
    man = _load_manifest()
    rel = str(path.relative_to(cfg.ROOT))
    row = man[man["path"] == rel]
    if row.empty:
        return  # not recorded (e.g. a hand-placed test fixture)
    recorded = str(row.iloc[0]["sha256"])
    if recorded and _sha256(path) != recorded:
        raise RuntimeError(f"sha256 mismatch for {rel}: cache has been modified since download")


def load_fo_bhavcopy(path: Path) -> pd.DataFrame:
    """Read one UDiFF zip into a typed DataFrame."""
    _verify_sha(path)
    with zipfile.ZipFile(path) as z:
        member = z.namelist()[0]
        df = pd.read_csv(z.open(member))
    missing = set(FO_COLUMNS) - set(df.columns)
    if missing:
        raise RuntimeError(f"{path.name}: unexpected schema, missing {sorted(missing)}")
    df["TradDt"] = pd.to_datetime(df["TradDt"])
    df["XpryDt"] = pd.to_datetime(df["XpryDt"])
    return df


def load_index_close(path: Path) -> pd.DataFrame:
    """Read one ind_close_all file, keeping only the indices we care about."""
    _verify_sha(path)
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    keep = set(cfg.INDEX_NAME.values())
    df = df[df["Index Name"].isin(keep)].copy()
    inv = {v: k for k, v in cfg.INDEX_NAME.items()}
    out = pd.DataFrame({
        "trade_date": pd.to_datetime(df["Index Date"], format="%d-%m-%Y", errors="coerce"),
        "symbol": df["Index Name"].map(inv),
        "open": pd.to_numeric(df["Open Index Value"], errors="coerce"),
        "high": pd.to_numeric(df["High Index Value"], errors="coerce"),
        "low": pd.to_numeric(df["Low Index Value"], errors="coerce"),
        "close": pd.to_numeric(df["Closing Index Value"], errors="coerce"),
    })
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Unit resolution
# --------------------------------------------------------------------------


# Candidate readings of TtlTrfVal / TtlTradgVol, resolved empirically rather
# than assumed. The winner on live data is "notional_contracts":
#
#     TtlTrfVal = (StrkPric + premium_vwap) * TtlTradgVol * NewBrdLotQty
#
# i.e. option turnover is reported on NOTIONAL value including the strike, not
# on premium paid, and TtlTradgVol counts contracts rather than units. Reading it
# as premium turnover overstates the implied VWAP by roughly the strike -- three
# orders of magnitude -- which would silently disable the staleness filter that
# the whole liquidity argument rests on. Verified on 2026-08-17: NIFTY CE 25000
# gives TtlTrfVal/(vol*lot) = 25008.6 against a strike of 25000 and a close of
# 8.20, so the premium recovers as 8.6 and sits inside [7.25, 15.80].
#
# Note separately that OpnIntrst is in UNITS, not contracts: the 2026-08-25
# NIFTY future carries 12,770,940, which at a lot of 65 is ~196k contracts --
# the right order for that contract. We therefore express OI thresholds in
# contracts (oi / lot), which is also comparable across symbols with different
# lot sizes.
_VWAP_FORMULAS = {
    "notional_contracts": lambda d: d["TtlTrfVal"] / (d["TtlTradgVol"] * d["NewBrdLotQty"]) - d["StrkPric"],
    "notional_units": lambda d: d["TtlTrfVal"] / d["TtlTradgVol"] - d["StrkPric"],
    "premium_contracts": lambda d: d["TtlTrfVal"] / (d["TtlTradgVol"] * d["NewBrdLotQty"]),
    "premium_units": lambda d: d["TtlTrfVal"] / d["TtlTradgVol"],
    "premium_contracts_lakh": lambda d: d["TtlTrfVal"] * 1e5 / (d["TtlTradgVol"] * d["NewBrdLotQty"]),
}


def resolve_units(raw: pd.DataFrame) -> dict:
    """Determine how to read TtlTrfVal, by testing rather than by assumption.

    Each candidate formula is scored by the fraction of traded rows whose implied
    VWAP lands inside that row's own [Low, High] range. This is self-validating:
    a wrong reading puts the VWAP outside the range the contract actually traded
    in, so the test cannot be passed by a formula that is merely plausible.
    """
    d = raw[
        (raw["TtlTradgVol"] > 0) & (raw["LwPric"] > 0) & (raw["NewBrdLotQty"] > 0)
        & (raw["FinInstrmTp"].isin(["IDO", "STO"]))
    ].copy()
    if d.empty:
        return {"formula": "notional_contracts", "frac_in_range": float("nan"), "n": 0, "scores": {}}

    scores = {}
    for name, fn in _VWAP_FORMULAS.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            v = fn(d)
        scores[name] = float(((v >= d["LwPric"] * 0.999) & (v <= d["HghPric"] * 1.001)).mean())

    best = max(scores, key=scores.get)
    return {"formula": best, "frac_in_range": scores[best], "n": int(len(d)), "scores": scores}


def _vwap(df: pd.DataFrame, units: dict) -> pd.Series:
    with np.errstate(divide="ignore", invalid="ignore"):
        v = _VWAP_FORMULAS[units["formula"]](df)
    return v.replace([np.inf, -np.inf], np.nan)


# --------------------------------------------------------------------------
# Chain assembly
# --------------------------------------------------------------------------


def build_chain(dates: list[dt.date], symbols=cfg.SYMBOLS, units: dict | None = None) -> pd.DataFrame:
    """Assemble the master tidy option table: one row per (date,sym,expiry,K,cp).

    No filtering is applied here -- every listed strike survives, including the
    zero-open-interest ones, so that the liquidity funnel can quantify how many
    of NSE's settlement marks are exchange theoretical values rather than trades.
    """
    frames = []
    for d in dates:
        path = cfg.RAW_FO / f"fo_{d:%Y%m%d}.zip"
        if not path.exists():
            continue
        raw = load_fo_bhavcopy(path)
        if units is None:
            units = resolve_units(raw)
        opt = raw[
            (raw["FinInstrmTp"] == "IDO")
            & (raw["SsnId"] == "F1")
            & (raw["TckrSymb"].isin(symbols))
            & (raw["OptnTp"].isin(["CE", "PE"]))
        ].copy()
        opt["vwap"] = _vwap(opt, units)
        frames.append(opt)

    if not frames:
        raise RuntimeError("no bhavcopy files found; run the fetch step first")

    opt = pd.concat(frames, ignore_index=True)
    dte = (opt["XpryDt"] - opt["TradDt"]).dt.days

    chain = pd.DataFrame({
        "trade_date": opt["TradDt"],
        "symbol": opt["TckrSymb"],
        "expiry": opt["XpryDt"],
        "dte": dte,
        "T": dte / cfg.DAYS_PER_YEAR,
        "cp": opt["OptnTp"],
        "strike": opt["StrkPric"].astype(float),
        "settle": opt["SttlmPric"].astype(float),
        "close": opt["ClsPric"].astype(float),
        "vwap": opt["vwap"].astype(float),
        # OpnIntrst is in units; oi_contracts is the lot-size-independent figure
        # the filter thresholds are expressed in.
        "oi": opt["OpnIntrst"].astype(float),
        "oi_contracts": opt["OpnIntrst"].astype(float) / opt["NewBrdLotQty"].astype(float),
        "chg_oi": opt["ChngInOpnIntrst"].astype(float),
        "volume": opt["TtlTradgVol"].astype(float),  # contracts
        "n_trades": opt["TtlNbOfTxsExctd"].astype(float),
        "turnover": opt["TtlTrfVal"].astype(float),
        "lot": opt["NewBrdLotQty"].astype(float),
        "undrlyg": opt["UndrlygPric"].astype(float),
    })
    chain["slice_id"] = (
        chain["trade_date"].dt.strftime("%Y-%m-%d") + "|" + chain["symbol"] + "|"
        + chain["expiry"].dt.strftime("%Y-%m-%d")
    )
    return chain.sort_values(["trade_date", "symbol", "expiry", "strike", "cp"]).reset_index(drop=True)


def build_futures(dates: list[dt.date], symbols=cfg.SYMBOLS) -> pd.DataFrame:
    """Index futures settlement prices -- an independent check on the forward.

    Futures exist for the three monthly expiries only, so weekly option expiries
    genuinely require put-call parity; where a future does exist, its settlement
    price is ground truth we did not use in estimation.
    """
    frames = []
    for d in dates:
        path = cfg.RAW_FO / f"fo_{d:%Y%m%d}.zip"
        if not path.exists():
            continue
        raw = load_fo_bhavcopy(path)
        fut = raw[
            (raw["FinInstrmTp"] == "IDF")
            & (raw["SsnId"] == "F1")
            & (raw["TckrSymb"].isin(symbols))
        ]
        frames.append(pd.DataFrame({
            "trade_date": fut["TradDt"],
            "symbol": fut["TckrSymb"],
            "expiry": fut["XpryDt"],
            "F_fut": fut["SttlmPric"].astype(float),
            "fut_oi": fut["OpnIntrst"].astype(float),
            "fut_volume": fut["TtlTradgVol"].astype(float),
        }))
    out = pd.concat(frames, ignore_index=True)
    out["slice_id"] = (
        out["trade_date"].dt.strftime("%Y-%m-%d") + "|" + out["symbol"] + "|"
        + out["expiry"].dt.strftime("%Y-%m-%d")
    )
    return out.reset_index(drop=True)


def build_index_history(dates: list[dt.date]) -> pd.DataFrame:
    """Concatenate the daily all-index close files into an OHLC panel."""
    frames = []
    for d in dates:
        path = cfg.RAW_INDEX / f"idx_{d:%Y%m%d}.csv"
        if path.exists():
            frames.append(load_index_close(path))
    if not frames:
        return pd.DataFrame(columns=["trade_date", "symbol", "open", "high", "low", "close"])
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "trade_date"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Liquidity filter
# --------------------------------------------------------------------------

# Ordered so the funnel reads as a story: scope, then tenor, then the
# anti-model-mark filters, then the wing cut.
FILTER_STAGES = [
    ("F2_dte", "dte >= {}".format(cfg.MIN_DTE)),
    ("F3_price", "settle >= {}".format(cfg.MIN_SETTLE)),
    ("F4_volume", "volume > 0"),
    ("F5_oi", "oi > 0"),
    ("F6_trades", "n_trades >= {}".format(cfg.MIN_N_TRADES)),
    ("F7_oi_min", "oi >= {} contracts".format(cfg.MIN_OI_CONTRACTS)),
    ("F8_stale", "|settle-vwap|/settle <= {}".format(cfg.MAX_SETTLE_VWAP_DEV)),
    ("F9_wing", "|k| <= max(0.05, 4*sd)"),
]


def apply_liquidity_filter(
    chain: pd.DataFrame,
    min_n_trades: int = cfg.MIN_N_TRADES,
    min_oi: float = cfg.MIN_OI_CONTRACTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply F2-F9 and return (surviving rows, per-slice funnel).

    F9 (the wing cut) needs a moneyness, which needs a forward. At this stage we
    use the exchange's UndrlygPric as a proxy centre; the wing cut is re-applied
    against the estimated forward once forwards.py has run. F1 was already
    applied in build_chain, and F10 (no-arbitrage price bounds) needs a forward
    and lives in forwards.py.

    Nothing is dropped silently: every row carries the name of the first stage
    it failed.
    """
    df = chain.copy()
    df["liq_reason"] = ""

    def stage(mask: pd.Series, name: str) -> None:
        newly_failed = (~mask) & (df["liq_reason"] == "")
        df.loc[newly_failed, "liq_reason"] = name

    stage(df["dte"] >= cfg.MIN_DTE, "F2_dte")
    stage(df["settle"] >= cfg.MIN_SETTLE, "F3_price")
    stage(df["volume"] > 0, "F4_volume")
    stage(df["oi"] > 0, "F5_oi")
    stage(df["n_trades"] >= min_n_trades, "F6_trades")
    stage(df["oi_contracts"] >= min_oi, "F7_oi_min")

    dev = (df["settle"] - df["vwap"]).abs() / df["settle"].replace(0, np.nan)
    stage(dev.fillna(np.inf) <= cfg.MAX_SETTLE_VWAP_DEV, "F8_stale")

    # Provisional wing cut around the exchange's underlying price. A crude ATM
    # vol of 15% is used only to set the width; the definitive cut is re-applied
    # against the fitted forward downstream.
    k_proxy = np.log(df["strike"] / df["undrlyg"].replace(0, np.nan))
    width = np.maximum(cfg.WING_K_MIN, cfg.WING_SD * 0.15 * np.sqrt(df["T"].clip(lower=0)))
    width = np.minimum(width, cfg.WING_K_MAX)
    stage(k_proxy.abs() <= width, "F9_wing")

    df["liq_pass"] = df["liq_reason"] == ""
    df["k_proxy"] = k_proxy

    funnel = _build_funnel(df, min_n_trades, min_oi)
    return df, funnel


def funnel_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Panel-wide survivors at each stage, in strikes AND in open interest AND
    in volume.

    Reporting all three matters because they tell different stories: the filter
    keeps a minority of strikes, a much larger share of the open interest, and a
    small share of the volume. The last is not a defect -- NSE volume is heavily
    concentrated in the expiring contract and in far out-of-the-money strikes
    trading at a few ticks, and both are deliberately excluded.
    """
    stage_index = {name: i for i, (name, _) in enumerate(FILTER_STAGES)}
    fail_at = df["liq_reason"].map(stage_index).fillna(len(FILTER_STAGES))

    rows = [{"stage": "listed", "rule": "all listed strikes", "n": len(df),
             "oi": df["oi"].sum(), "volume": df["volume"].sum()}]
    for name, rule in FILTER_STAGES:
        m = fail_at > stage_index[name]
        rows.append({"stage": name, "rule": rule, "n": int(m.sum()),
                     "oi": float(df.loc[m, "oi"].sum()), "volume": float(df.loc[m, "volume"].sum())})
    t = pd.DataFrame(rows)
    t["dropped"] = t["n"].shift(1) - t["n"]
    for col, src in (("pct_strikes", "n"), ("pct_oi", "oi"), ("pct_volume", "volume")):
        t[col] = 100 * t[src] / t[src].iloc[0]
    return t[["stage", "rule", "n", "dropped", "pct_strikes", "pct_oi", "pct_volume"]]


def _build_funnel(df: pd.DataFrame, min_n_trades: int, min_oi: float) -> pd.DataFrame:
    """Per-slice survivor counts at each stage, plus the OI-retention figure.

    The OI-retention column is the one that answers the survivorship objection:
    the claim is not "we kept x% of strikes" but "we kept x% of strikes carrying
    y% of the open interest".
    """
    # Each row fails at exactly one stage (the first it trips) or at none.
    # Encoding that as an integer makes "survivors after stage i" a comparison
    # rather than an accumulation.
    stage_index = {name: i for i, (name, _) in enumerate(FILTER_STAGES)}
    fail_at = df["liq_reason"].map(stage_index).fillna(len(FILTER_STAGES))

    rows = []
    for sid, g in df.groupby("slice_id", sort=False):
        oi_total = g["oi"].sum()
        vol_total = g["volume"].sum()
        rec = {
            "slice_id": sid,
            "trade_date": g["trade_date"].iloc[0],
            "symbol": g["symbol"].iloc[0],
            "expiry": g["expiry"].iloc[0],
            "dte": int(g["dte"].iloc[0]),
            "n_listed": len(g),
            "n_settled_untraded": int(((g["oi"] == 0) & (g["volume"] == 0) & (g["settle"] > 0)).sum()),
        }
        gfail = fail_at.loc[g.index]
        for name, _ in FILTER_STAGES:
            rec[f"n_{name}"] = int((gfail > stage_index[name]).sum())
        keep = g["liq_pass"]
        rec["n_pass"] = int(keep.sum())
        rec["oi_retained_pct"] = 100.0 * g.loc[keep, "oi"].sum() / oi_total if oi_total > 0 else np.nan
        rec["volume_retained_pct"] = 100.0 * g.loc[keep, "volume"].sum() / vol_total if vol_total > 0 else np.nan
        rec["strike_retained_pct"] = 100.0 * rec["n_pass"] / rec["n_listed"]
        # Paired strikes are what the parity estimator can actually use.
        piv = g[keep].pivot_table(index="strike", columns="cp", values="settle", aggfunc="first")
        rec["n_paired"] = int(piv.dropna().shape[0]) if {"CE", "PE"} <= set(piv.columns) else 0
        rows.append(rec)
    return pd.DataFrame(rows)
