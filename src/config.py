"""Frozen configuration for the volatility-surface project.

Every threshold used anywhere in the pipeline lives here, with a justification.
This file exists so that "we did not tune thresholds per date" is a checkable
claim rather than an assertion: the thresholds are set once from the Gate-1
sensitivity sweep and then applied identically to every trade date.

Nothing downstream may hardcode a threshold. If a number matters, it is here.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW_FO = DATA / "raw" / "fo"
RAW_INDEX = DATA / "raw" / "index"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
MANIFEST = DATA / "raw" / "manifest.csv"

for _p in (RAW_FO, RAW_INDEX, PROCESSED, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Data scope
# --------------------------------------------------------------------------

# 62 trading days verified available at plan time (2026-05-20 .. 2026-08-17).
# We ask for 60; discover_trading_days walks back until it has them.
N_TRADING_DAYS = 60
END_DATE = dt.date(2026, 8, 17)

# Index closes are pulled deeper than the option panel so that a trailing
# realized-vol window is defined on the first option date (v2 diagnostic).
N_INDEX_DAYS = 120

SYMBOLS = ("NIFTY", "BANKNIFTY")
PRIMARY_SYMBOL = "NIFTY"  # full SSVI + Heston pipeline; BANKNIFTY is secondary

# Maps our symbol to the name used in NSE's ind_close_all_DDMMYYYY.csv file.
INDEX_NAME = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank"}

# --------------------------------------------------------------------------
# NSE endpoints and fetch policy
# --------------------------------------------------------------------------

# The legacy F&O bhavcopy (archives.nseindia.com/content/historical/DERIVATIVES/
# {yyyy}/{MMM}/fo{dd}{MMM}{yyyy}bhav.csv.zip) was discontinued 2024-07-08 per NSE
# Circular 62424 in favour of UDiFF. jugaad-data 0.35.2 still points at the old
# path and raises BadZipFile; hence we fetch UDiFF directly.
FO_URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
INDEX_URL = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{dmy}.csv"

# nsearchives 403s a bare request. Priming this page on the same Session sets the
# Akamai cookies (_abck, bm_sz) that the archive host checks.
PRIME_URL = "https://www.nseindia.com/all-reports-derivatives"

# Accept-Encoding deliberately excludes 'br': NSE will serve brotli if offered.
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:109.0) Gecko/20100101 Firefox/118.0",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Referer": PRIME_URL,
}

# NSE publishes no rate limit; 3 req/s is the de-facto ecosystem convention and
# sustained hammering gets the IP soft-banned. 0.75s is comfortably inside it.
NSE_SLEEP_S = 0.75
NSE_TIMEOUT_S = 30
NSE_RETRIES = 3

# --------------------------------------------------------------------------
# Liquidity filter (F1-F10). See plan.md for the funnel table.
#
# These are frozen after the Gate-1 sensitivity sweep. Do not tune per date.
# --------------------------------------------------------------------------

# F2: at 1 DTE the parity regression returned an implied rate of -314%; total
# variance is ~1e-5 and the wings are pure discretization noise.
MIN_DTE = 5

# F3: the option tick is 0.05. Below 0.50 a one-tick quantization error is >=10%
# of the price, so the inverted IV is dominated by tick noise.
MIN_SETTLE = 0.50

# F6: TtlNbOfTxsExctd. A settlement mark backed by a handful of prints is not
# anchored in two-sided trading. Swept over {10, 25, 50} at Gate 1.
MIN_N_TRADES = 25

# F7: excludes strikes that are listed but never adopted. Expressed in CONTRACTS
# (OpnIntrst / NewBrdLotQty), because the bhavcopy reports open interest in units
# and lot sizes differ across symbols -- NIFTY 65 vs BANKNIFTY 30 -- so a raw-OI
# threshold would silently be twice as strict on one as the other.
#
# Set to 100 from the Gate-1 sweep, at min_n_trades=25, over the 60-day panel:
#     min_oi   strikes kept   OI kept   slices with >=12 strikes
#        100        23.7%      42.0%              579
#        500        16.8%      41.6%              509
#       2000         9.9%      39.7%              404
# Tightening from 100 to 500 costs 70 usable slices and buys 0.5pp of open
# interest, because F4/F5/F6 (traded, has OI, >=25 prints) already exclude the
# never-adopted strikes this filter was aimed at. Frozen here and applied
# identically to every date.
MIN_OI_CONTRACTS = 100

# F8: stand-in for the bid-ask spread, which EOD bhavcopy does not carry. VWAP is
# where the contract actually traded; SttlmPric is the exchange's mark. A wide
# gap between them means the mark is model-driven rather than trade-driven.
MAX_SETTLE_VWAP_DEV = 0.15

# F9: strike range in units of the slice's own uncertainty, so short-dated slices
# are not judged on the same absolute width as long-dated ones.
WING_SD = 4.0
WING_K_MIN = 0.05
WING_K_MAX = 0.60

# F10: tolerance on the no-arbitrage price bounds before a quote is declared
# uninvertible.
ARB_BOUND_EPS = 0.01

# --------------------------------------------------------------------------
# Forward / rate estimation
# --------------------------------------------------------------------------

# Placeholder rate used to bootstrap the per-strike synthetic forwards before the
# panel-pooled estimate exists. V06b demonstrates the surface is invariant to
# this choice across [4%, 8%], which is why a placeholder is acceptable.
R_REF = 0.065

# ATM band for the parity root-find: min(ATM_BAND_K, ATM_BAND_SD * sigma * sqrt(T)).
ATM_BAND_K = 0.05
ATM_BAND_SD = 2.0
ATM_BAND_MIN_STRIKES = 6  # floor: always include this many strikes nearest F0

# Bracket for the brentq root-find on F, as a fraction of the seed F0.
F_BRACKET = 0.03

# Blend band: inside this |k|, call and put IVs are averaged rather than taking
# the OTM side only.
BLEND_BAND_K = 0.025

# A per-expiry rate is called "identified" only if its 95% CI half-width is
# inside 200bp. On EOD settlement data this is expected to be False almost
# everywhere -- that is the finding, not a failure.
R_IDENTIFIED_CI_HALFWIDTH = 0.02

# Grid for the rate-invariance sweep (V06e/V06f).
R_SENSITIVITY_GRID = (0.040, 0.055, 0.065, 0.080)

# Invariance is judged on the median and the 95th percentile across slices, with
# the maximum reported alongside but not gated -- gating a maximum over 1,400
# slices tests the worst slice, not the surface.
#
# The MEDIAN gate comes from theory: d(sigma)/dr ~ sigma*T near the money, which
# at sigma=0.11 and T=0.37 (the longest admitted maturity) is 0.10 vol points for
# dr=2.5%. Measured median is 0.034, comfortably inside it.
#
# The P95 gate is set relative to the tolerance the surface is actually judged
# against: rate misspecification should not consume more than a third of the SVI
# fit tolerance (SVI_RMSE_TOL below), or it would be competing with the thing we
# are trying to measure. That gives 0.75/3 = 0.25. The first-order ATM formula
# does not bound the wings, where the sensitivity is larger; measured p95 is
# 0.166, so a +/-2.5pp error in the assumed rate costs about a fifth of the fit
# tolerance at the 95th percentile.
MAX_MEDIAN_DIV_VOLPTS = 0.10
MAX_P95_DIV_VOLPTS = 0.25
MAX_P95_DF_BPS = 3.0

# Target per-slice vega-weighted SVI fit error, in vol points (Gate 2).
SVI_RMSE_TOL = 0.75

# Parity-implied carry ln(F/S)/T versus futures-implied carry, in percentage
# points. The listed future never enters the option-chain estimation, so this is
# a genuine out-of-sample cross-check.
MAX_CARRY_VS_FUT_PP = 0.50

# --------------------------------------------------------------------------
# Slice admission gates
# --------------------------------------------------------------------------

MIN_PAIRED_BAND = 8      # strikes with both CE and PE inside the ATM band
MIN_LIQUID_STRIKES = 12  # below this a slice is flagged low_dof and excluded
LOW_DOF_STRIKES = 8      # below this the slice is rejected outright

MAX_F_IQR_BPS = 10.0        # dispersion of per-strike synthetic forwards
WARN_F_IQR_BPS = 25.0
MAX_ATM_IV_GAP_VOLPTS = 0.25  # post-fit CE vs PE ATM implied vol gap
WARN_ATM_IV_GAP_VOLPTS = 0.75
MAX_F_VS_FUT_BPS = 15.0       # parity forward vs IDF futures settlement
WARN_F_VS_FUT_BPS = 30.0
MAX_PARITY_RESID_BPS = 5.0    # median |C-P-D(F-K)| in bps of F

# --------------------------------------------------------------------------
# Numerics
# --------------------------------------------------------------------------

SEED = 20260818

DAYS_PER_YEAR = 365.0  # ACT/365F
TRADING_DAYS = 252

IV_LO = 1e-4
IV_HI = 5.0
IV_TOL = 1e-10
IV_MAX_NEWTON = 12

# SVI
SVI_KGRID_N = 401
# Wide pad used only for the extrapolation DIAGNOSTIC. The arbitrage gate itself
# runs on the observed strike range: a fitted slice says nothing reliable about
# moneyness where no option trades, and judging it there reported a 78%
# violation rate for surfaces that are arbitrage-free everywhere tradable.
SVI_KGRID_PAD = 0.25
# Margin beyond the data over which the repair pass enforces g >= 0, so the
# fitted slice stays usable slightly outside the quoted strikes.
SVI_POLISH_PAD = 0.05
SVI_G_TOL = -1e-8          # min_k g(k) must clear this
SVI_DENSITY_TOL = 1e-3     # |integral p(k) dk - 1|
SVI_LEE_BOUND = 2.0        # b(1+|rho|) <= 2 in total-variance convention

# SSVI success criteria (4-criterion v1 table; the 9-criterion version is v2)
SSVI_MAX_RMSE_VOLPTS = 1.5
SSVI_MAX_RMSE_RATIO = 1.5   # vs aggregate per-slice SVI
SSVI_ETA_BOUND = 2.0        # eta * (1 + |rho|) <= 2 implies no butterfly arb

# COS
COS_N = 512
COS_L = 12.0
COS_N_GRID = (32, 64, 128, 256, 512, 1024, 2048, 4096)
COS_L_GRID = (8.0, 10.0, 12.0, 16.0, 24.0)

# Monte Carlo. v1 uses full-truncation Euler for Heston and measures the
# discretization bias by refining dt rather than assuming it away.
MC_N_PAIRS = 100_000
MC_DT_GRID = (1 / 63, 1 / 252, 1 / 1008)
MC_STEPS_PER_YEAR = 252

# Finite-difference bumps for the Greeks agreement check.
FD_BUMP_S = 1e-4      # relative
FD_BUMP_VOL = 1e-4    # absolute
FD_BUMP_T = 1e-5
FD_BUMP_R = 1e-6
FD_REL_TOL = 1e-6

# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

MONEYNESS_BUCKETS = (-0.20, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.20)
TENOR_BUCKETS = (5, 10, 21, 45, 90, 10_000)  # in calendar days to expiry
