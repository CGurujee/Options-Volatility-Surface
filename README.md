# Arbitrage-free implied volatility surface + multi-model option pricing

NSE index options (NIFTY, BANKNIFTY), end-of-day settlement data, 60 trading days.

Construct an arbitrage-free implied volatility surface from exchange settlement prices, then
price options under Black-76 and a Heston model calibrated to that surface, cross-validating
every engine against an independent one.

**The rule this repository is built on: a number that is not produced by a check in
`src/validation.py` does not appear in this README.** Every figure quoted below carries the id of
the check that produced it, and those checks are re-run end to end by `python -m src.pipeline`.
Where a method fails or a quantity turns out not to be identifiable, that is reported rather than
worked around — several of the more interesting results in here are of exactly that kind.

---

**87 checks across four gates: 53 PASS · 34 REPORT · 0 FAIL.**
Full register in [`results/results_summary.csv`](results/results_summary.csv).

## Contents

- [What the data actually is](#what-the-data-actually-is)
- [Phase 1 — data path, forwards, inversion](#phase-1--data-path-forwards-inversion)
- [Phase 2 — the surface](#phase-2--the-surface)
- [Phase 3 — pricing and cross-validation](#phase-3--pricing-and-cross-validation)
- [Phase 4 — Greeks and diagnostics](#phase-4--greeks-and-diagnostics)
- [Method notes](#method-notes)
- [Running it](#running-it)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)

---

## What the data actually is

NSE publishes a daily F&O *bhavcopy*: one row per listed contract with the day's open, high, low,
close, settlement price, open interest, volume and traded value. These are **end-of-day settlement
marks, not live quotes**. There are no bid/ask spreads, no intraday timestamps, and no guarantee
that a given row corresponds to a trade at all. Three consequences shape the whole pipeline.

**The published data source for this is broken.** The commonly used `jugaad-data` library
(`jugaad_data.nse.bhavcopy_fo_save`) still requests the legacy archive path

```
/content/historical/DERIVATIVES/{yyyy}/{MMM}/fo{dd}{MMM}{yyyy}bhav.csv.zip
```

which NSE discontinued on 2024-07-08 (Circular 62424) in favour of the UDiFF common bhavcopy. The
request 404s and the library's `@unzip` decorator raises `BadZipFile`. Its March-2026 repair for
the format change covered the equity segment only; the F&O path is unchanged as of v0.35.2.
`src/data_io.py` fetches UDiFF directly instead, with a cookie-primed session, a 0.75 s request
spacing, and a sha256 manifest so that a re-run reads provably identical bytes and makes no
network calls.

**Settlement prices exist for strikes that never traded.** 37.8% of listed strikes in the panel
carry a published settlement price while holding zero open interest and zero volume (`V02a`).
Those are the exchange's own theoretical marks. Fitting a smile to unfiltered settlement data
therefore recovers *NSE's pricing model*, not the market's prices — so the liquidity filter is
load-bearing rather than cosmetic.

![Settlement marks versus traded strikes](results/g1a_liquidity_filter.png)

The grey points are strikes that carry a settlement price but failed the liquidity filter. They
trace smooth, dense, near-analytic arcs because they *are* analytic. The blue points — the strikes
that actually traded — form a noisier and materially different smile. On BANKNIFTY 27 Oct the
panel is 242 model marks against 13 real ones. The grey points split into two branches because
each strike appears twice, once per option type, and the in-the-money leg's stale mark does not
agree with the out-of-the-money leg.

**Turnover is not what it looks like.** `TtlTrfVal` for options is *notional* turnover including
the strike, on contracts rather than units:

```
premium_vwap = TtlTrfVal / (TtlTradgVol * NewBrdLotQty) - StrkPric
```

This is resolved empirically rather than assumed. `src/data_io.resolve_units` scores five
candidate readings by the fraction of traded rows whose implied VWAP lands inside that row's own
`[Low, High]` range — a test a wrong reading cannot pass. The winner scores **1.0000** across
14,577 rows; every rival scores **0.0000** (`V02d`). Reading it as premium turnover would have
overstated the implied VWAP by roughly three orders of magnitude and silently disabled the
staleness filter that the liquidity argument depends on. Separately, `OpnIntrst` is reported in
units, not contracts, so open-interest thresholds are applied as `oi / lot`.

---

## Phase 1 — data path, forwards, inversion

**Gate 1: 17 PASS · 0 WARN · 0 FAIL · 9 REPORT** — [`results/gate1_checks.csv`](results/gate1_checks.csv),
full log in [`results/gate1_run.txt`](results/gate1_run.txt).

Panel: 60 trading days, 2026-05-22 to 2026-08-17, NIFTY and BANKNIFTY. 165,737 listed contract-days
in, 477 slices admitted, median 66 liquid strikes per admitted slice.

### Recovering the forward

Everything is priced in **Black-76 on the forward** rather than on spot, which removes the interest
rate from the option value entirely — in forward terms `c = C/D = F·N(d₁) − K·N(d₂)` contains no
`r`, and the rate enters only through the discount factor multiplying the whole price.

The forward is estimated per expiry by **zeroing the vega-weighted call-minus-put implied
volatility gap** across a near-ATM band:

```
Δ(F) = Σ_j  ν_j · [ σ_call(K_j; F) − σ_put(K_j; F) ]  = 0
```

`σ_call − σ_put` is strictly decreasing in `F` at every strike, so the root is unique and Brent
finds it. Two reasons to prefer this to a price-space regression of `(C−P)` on `K`: the objective
*is* the acceptance metric, so the gate measures the same quantity the estimator optimised; and
price-space least squares weights a stale deep-wing mark equally with an ATM one, while the
unweighted vol gap over-weights the wings by `1/vega`. Vega weighting on a near-ATM band is the
correct middle.

| Result | Value | Check |
|---|---|---|
| Median parity residual, ATM band | **1.40 bps** of F | `V03` |
| Median dispersion (IQR) of per-strike synthetic forwards | **2.95 bps** | `V03b` |
| Median &#124;F_parity − F_future&#124;, 301 slices with a listed future | **2.99 bps** | `V04` |
| Max &#124;F_parity − F_future&#124; | 17.6 bps | `V04b` |
| Median ATM call/put implied-vol gap | **0.076 vol points** | `V05` |
| 95th percentile ATM call/put gap | 0.367 vol points | `V05b` |
| Quotes inverted successfully | 97.5% | `V07a` |
| Inversion convergence failures | **0** | `V07c` |

The forward comparison against the listed index future is a genuine out-of-sample check: futures
settlement prices never enter the estimation, and they exist only for the three monthly expiries,
so weekly expiries genuinely require parity.

![Put-call parity forward recovery](results/g1b_synthetic_forwards.png)

### The rate is not identifiable; the forward is

Parity gives `C − P = D·(F − K)`, so a regression on `K` has slope `−D` and the implied rate is
`r = −ln(D)/T`. Propagating the variance,

```
Var(D̂) = σ_ε² / Σ_j (K_j − K̄)²        ⟹        se(r̂) ≈ se(D̂) / T
```

With around 60 strikes, `sd(K) ≈ 1400` index points and settlement residuals reaching several
hundred points in the stale wings, `se(D̂) ≈ 1.8e-3`, which puts `se(r̂)` near **8%** at `T = 0.022`.
That is not noise to be averaged away — the information is not in the data. Measured across the
panel, the 95% confidence half-width falls from 26% to 1.4% as maturity grows, and the share of
expiries with an identified rate goes from 0% to 69%:

| days to expiry | slices | median CI half-width | % identified |
|---|---|---|---|
| 5–10 | 39 | 25.9% | 0.0% |
| 10–21 | 121 | 18.6% | 0.0% |
| 21–45 | 115 | 6.0% | 2.2% |
| 45–90 | 150 | 4.7% | 14.5% |
| 90+ | 43 | 1.4% | 68.9% |

Only **8.8%** of expiries clear a 200 bp interval overall (`V06a`).

![Rate identification](results/g1c_rate_identification.png)

**What the options do identify is net carry.** An index forward satisfies `F = S·exp((r−q)T)`, so
the forward pins down `r − q` and cannot separate funding from dividend yield. Quoting an
"options-implied risk-free rate" would assert an identification this data does not provide. Carry
is computed directly as `ln(F/S)/T` and cross-checked against the same quantity implied by the
listed future:

| Result | Value | Check |
|---|---|---|
| Median &#124;parity carry − futures carry&#124; | **0.29 pp** | `V06c` |
| 95th percentile | 0.83 pp | `V06d` |

Measured carry runs roughly 4.9–6.2% for NIFTY and 5.5–6.9% for BANKNIFTY across maturity buckets,
rising with tenor.

**And the rate we cannot identify is one that barely matters.** Refitting the entire panel across
`r ∈ [4%, 8%]` — a ±2.5 pp band around the assumed 6.5% — moves implied volatilities by a median of
**0.034** and a 95th percentile of **0.166** vol points (`V06e`, `V06e2`), and forwards by a p95 of
**1.75 bps** (`V06f`). The p95 gate is set at a third of the Phase-2 surface fit tolerance, on the
principle that rate misspecification must not compete with the thing being measured. Turning an
unidentifiable nuisance parameter into a measured non-issue is a stronger result than publishing a
point estimate the data cannot support.

> An earlier version of this module estimated a panel-pooled discount rate by minimising the
> call/put vol gap over the ATM band. That estimator is unsound — `C − P = D(F − K)` carries
> information about `D` only through `F − K`, which the ATM band drives to zero by construction —
> and it returned 11.1% against a plausible funding rate near 6.5%. It was removed rather than
> patched.

### The liquidity filter

An ordered funnel; every dropped row records the first stage it failed, and nothing is discarded
silently.

| stage | rule | strikes kept | of open interest | of volume |
|---|---|---|---|---|
| listed | all listed strikes | 100.0% | 100.0% | 100.0% |
| F2 | days to expiry ≥ 5 | 93.2% | 62.9% | 17.6% |
| F3 | settle ≥ 0.50 | 92.6% | 62.8% | 17.6% |
| F4 | volume > 0 | 45.5% | 62.8% | 17.6% |
| F5 | open interest > 0 | 45.5% | 62.8% | 17.6% |
| F6 | ≥ 25 trades | 34.2% | 62.4% | 17.6% |
| F7 | open interest ≥ 100 contracts | 30.8% | 62.3% | 17.6% |
| F8 | &#124;settle − vwap&#124;/settle ≤ 0.15 | 25.3% | 44.4% | 8.8% |
| F9 | &#124;k&#124; ≤ max(0.05, 4σ√T) | **23.7%** | **42.0%** | **8.6%** |

F8 is the stand-in for the bid/ask spread the data does not carry: VWAP is where the contract
actually traded, the settlement price is the exchange's mark, and a wide gap between them means the
mark is model-driven. The panel-wide volume figure is low by construction — the `dte ≥ 5` cut alone
removes 82.4% of panel volume because NSE volume concentrates overwhelmingly in the expiring
contract. The figure that answers the survivorship objection is per slice: within the 579 slices
surviving with at least 12 strikes, the retained strikes carry a **median 92% of that slice's open
interest**.

Thresholds were chosen once from a sensitivity sweep at Gate 1
([`results/gate1_threshold_sweep.csv`](results/gate1_threshold_sweep.csv)), frozen in
`src/config.py` with a written justification each, and applied identically to every date. No
fit-driven outlier removal is performed anywhere: the surface is never used to decide which quotes
enter the surface.

---

## Phase 2 — the surface

**Gate 2: 14 PASS · 16 REPORT · 0 FAIL** — [`results/gate2_checks.csv`](results/gate2_checks.csv).
477 slices fitted.

### SVI slices

Raw SVI `w(k) = a + b(ρ(k−m) + √((k−m)² + σ²))`, with `w'` and `w''` in closed form so nothing in
the arbitrage check is ever a finite difference. Calibration uses the **quasi-explicit reduction**:
substituting `y = (k−m)/σ`, `z = √(y²+1)` makes `w = a + d·y + c·z` *linear* in `(a, d, c)`, so the
five-parameter problem collapses to a 2-D search over `(m, σ)` wrapping a small convex inner
solve. Direct 5-parameter least squares on SVI is multi-modal along a nearly flat `(m, σ)` ridge
and lands in different basins from different seeds; this does not.

| Result | Value | Check |
|---|---|---|
| Median vega-weighted fit error | **0.115 vol points** | `V09b` |
| 90th percentile | 0.260 vol points | `V09c` |
| At-the-money bucket, all tenors | 0.176 vol points | `V09h` |
| Median bucket bias | 0.094 vol points | `V09e` |

![Fitted smiles](results/g2a_smiles.png)

### Both static arbitrage conditions, checked explicitly

**Butterfly** is Gatheral's `g(k) ≥ 0`, which is exactly the statement that the implied density is
non-negative:

```
g(k) = (1 − k·w'/(2w))² − (w'²/4)(1/w + 1/4) + w''/2
p(k) = g(k)/√(2πw) · exp(−d₂²/2)
```

Slices that fail are repaired by a penalty pass and, if that fails, flagged and excluded — never
silently kept.

**Calendar** is `w(k, T₂) ≥ w(k, T₁)` between consecutive maturities.

| Result | Value | Check |
|---|---|---|
| Slices butterfly-free on the observed strike range | **98.7%** (471/477) | `V10a` |
| Slices flagged and excluded | 6 | `V10b` |
| Maturity pairs passing the calendar condition (per-slice SVI) | **94.4%** (338/358) | `V12c` |
| Worst calendar violation | −5.4e-4 in total variance | `V12a` |
| Density integral, slices off Lee's boundary | 6.6e-7 from 1 | `V11` |

![Calendar condition](results/g2b_calendar.png)

**Both checks are evaluated on the range where quotes exist, and that choice is load-bearing.**
The liquidity wing cut scales with `√T`, so an 8-day slice carries strikes only to |k| ≈ 0.08 while
a 90-day slice reaches 0.25. Judging both on a fixed ±0.25 grid compares one fitted curve against
another's *extrapolation* over most of its width, and two SVI curves extrapolated past their data
generally cross. Measured on this panel:

| evaluation range | slices with `g < 0` | maturity pairs failing calendar |
|---|---|---|
| observed strikes | **1.3%** | **5.6%** |
| observed ± 0.05 | 2.9% | — |
| observed ± 0.25 | 33.3% | 74% |
| k = ±2, ±5 | 79.5% | — |

Reporting the last row would claim a 79% arbitrage rate for a surface that is arbitrage-free
everywhere anyone can trade it. The wide ranges are published as diagnostics (`V10d`, `V10e`,
`V12e`) but the gate is the quoted range.

### SSVI — the globally arbitrage-free surface

```
w(k, θ) = (θ/2){1 + ρφ(θ)k + √((φ(θ)k + ρ)² + 1 − ρ²)},   φ(θ) = η/(θ^γ(1+θ)^{1−γ})
```

Every SSVI slice maps *exactly* to a raw SVI slice (`a = θ(1−ρ²)/2`, `b = θφ/2`, `m = −ρ/φ`,
`σ = √(1−ρ²)/φ`; verified to 1e-15), so SSVI's arbitrage certification runs through the identical
`g(k)` code path as the per-slice fits — there is no second implementation to get wrong.

No-calendar is imposed *structurally* by writing `θ_{j+1} = θ_j + exp(u_{j+1})`, so the optimiser
cannot express a violating surface. No-butterfly follows from the single constraint
**`η(1+|ρ|) ≤ 2`**, derived rather than cited: for this `φ`, `θφ < η` and `θφ² ≤ η²` for `γ ≤ ½`,
so `η(1+|ρ|) ≤ 2` implies both Gatheral–Jacquier conditions. Mapped back it reads
`b(1+|ρ|) < 2` — exactly Lee's bound in the convention `svi.py` uses, and that agreement is a unit test.

| Result | Value | Check |
|---|---|---|
| Surfaces meeting all four success criteria | **63.9%** (76/119) | `V13b` |
| Median SSVI fit error | **0.597 vol points** | `V13c` |
| Worst `min g` across every SSVI surface | +0.307 | `V13e` |
| Worst `min Δw` (calendar) | +1.6e-4 | `V13f` |
| Worst `η(1+ρ)` | 1.999 ≤ 2 | `V13g` |

**SSVI never violates either condition anywhere**, which per-slice SVI does. The cost of that is
measured: SSVI fits **3.75× looser** than unconstrained per-slice SVI (`V13d`) — 0.597 against
0.115 vol points. That ratio is reported, not gated: when the reference is near-exact, any global
parameterisation looks poor by ratio while remaining far inside any tolerance that matters.

![Surface and densities](results/g2c_surface.png)

### A finding about SVI's identifiability

**79.4% of fitted slices sit exactly on Lee's moment bound**, `b(1+|ρ|) = 2.0000` (`V11b`). This is
an identification problem, not a coding error: quotes span only about ±10% in log-moneyness, over
which many `(b, ρ, σ)` triples reproduce the same local curvature, so the parameter controlling the
*asymptotic* wing slope is not pinned by the data and the optimiser drifts to its constraint.
In-sample fit is unaffected (median RMSE 0.109 vol points on saturated slices against 0.154 on the
rest), but the extrapolated wings and the far tails of the implied density are not usable — which
is why the density integral is reported over the unsaturated slices, where the tail is integrable
and the integral is defined.

![Fit error by moneyness and tenor](results/g2d_residuals.png)

---

## Phase 3 — pricing and cross-validation

**Gate 3: 16 PASS · 7 REPORT · 0 FAIL** — [`results/gate3_checks.csv`](results/gate3_checks.csv).

### The COS pricer, validated one rung at a time

Each rung isolates exactly one thing, so a failure localises itself.

| # | Test | Result | Check |
|---|---|---|---|
| 1 | COS fed a known (GBM) CF vs Black-76 — the *machinery* alone | **3.4e-16** of F | `V14a` |
| 2 | Heston CF at `ξ → 0` vs Black-76 — the *characteristic function* | 7.6e-7 vol points | `V14b` |
| 3 | COS vs **Lewis quadrature** — an independent numerical method | **1.0e-8** of F | `V15` |
| 4 | COS put-call parity | 9.5e-18 of F | `V16a` |
| 5 | Martingale identity `φ(−i) = 1` | exactly 0 | `V16b` |
| 6 | COS at N=512 vs a 4× finer grid | 7.6e-17 of F | `V16d` |
| 7 | Price spread across L ∈ {8…24} | 2.6e-6 of F | `V16e` |

Rung 3 matters most: `scipy.integrate.quad` on the Lewis single integral is a genuinely different
derivation and a different numerical method, so agreement is evidence rather than two
implementations of one formula agreeing with each other.

Rung 2 has a subtlety worth recording. The Heston CF carries `ξ²` in the denominators of both `C`
and `D`, so `ξ → 0` is numerically a 0/0 form. The error against Black-76 is **V-shaped in ξ** —
2.2e-1, 2.3e-3, 2.3e-5, **7.6e-7**, 2.1e-2, 7.7e+0 vol points at ξ = 1e-1 … 1e-8. Model error falls
as O(ξ²) while floating-point error grows as O(1/ξ²); 1e-4 is the crossover. Testing the limit at
1e-8 measures double precision, not the model.

![COS convergence](results/g3a_cos_convergence.png)

The CF uses the **branch-correct `g₂` formulation**. The naive `g₁` form crosses the principal-log
branch cut at long maturity and high vol-of-vol (the "little Heston trap"), making prices
discontinuous. The regression test ships with a **positive control**: at `τ=3, ξ=1.5` the `g₂` form
scores 0.0014 rad of maximum phase jump and the `g₁` form scores **0.168** (`V16c`), so the test
demonstrably detects the bug rather than merely passing.

### Monte Carlo cross-validation

Agreement is never claimed as a bare price difference. For each contract we report
`z = (P_COS − P_MC)/SE_MC` and summarise against the χ² distribution. A 2 bps agreement means
nothing if the standard error is 3 bps, and means the analytic price is *wrong* if it is 0.1 bps.

| Test | Result | Check |
|---|---|---|
| BSM-MC (exact terminal) vs Black-76 | χ²(21) **p = 0.994**, max\|z\| = 1.43 | `V17a`, `V17b` |
| — median difference | 0.19 bps of F, against a 0.29 bps standard error | `V17c` |
| Heston COS vs full-truncation Euler MC | χ²(21) **p = 0.659**, max\|z\| = 1.59 | `V18a`, `V18b` |
| — median difference | **0.84 bps of F, against a 1.23 bps standard error** | `V18c` |
| Martingale error `E[S_T]/F − 1` | 1.84 bps | `V19` |

![COS versus Monte Carlo](results/g3b_mc_vs_cos.png)

One subtlety that silently invalidates such claims: under antithetic sampling the independent unit
is the **pair**, not the path. Computing the standard error over paths understates it by up to √2
and would inflate every agreement claim. The estimator reduces to pair means first, and a unit test
asserts it.

**The Euler bias is bounded, not measured.** Full-truncation Euler is biased under Feller violation,
so the bias is studied by refining `dt` rather than assumed away. Measured at `dt` ∈ {1/63, 1/252,
1/1008} it comes out 1.24, 0.42 and 1.50 bps — *not monotone*, because at 40,000 pairs the Monte
Carlo standard error is ~1.9 bps at every step size. The honest statement is that the discretisation
bias sits below the noise floor (max |bias|/SE = 0.96, `V20b`); resolving it would need a far larger
path count. Andersen's QE scheme is the natural upgrade and is left as future work.

![Euler discretisation bias](results/g3c_dt_bias.png)

### Heston calibrated to the surface

Calibrated to **market out-of-the-money implied vols** — the same filtered quotes that fed SVI —
vega-weighted, equal weight per maturity, entirely in forward space so neither `r` nor `q` enters.
Not to SVI-fitted vols (that is calibrating a model to a model) and not to prices (price space
weights the money by ~100× and blinds the fit to the skew Heston exists to capture). `ρ` is not
constrained negative; its sign is a result.

| Result | Value | Check |
|---|---|---|
| Median RMSE across 10 surfaces | **0.82 vol points** | `V22a` |
| Median RMSE at the **shortest** maturity | **1.36 vol points** | `V22b` |
| Median RMSE at the **longest** maturity | 0.87 vol points | `V22c` |
| Surfaces violating Feller `2κθ̄ < ξ²` | **100%** | `V22d` |
| Median relative spread of `ρ` across the basin | 2.1e-4 | `V22e` |
| Median relative spread of `κ` across the basin | 1.2e-3 | `V22f` |

**The shortest maturity is the worst bucket, and that was pre-registered.** Heston is a diffusion:
its short-dated skew decays like `√T` while the market's is roughly flat. Pooled across dates the
RMSE by tenor runs **1.84 → 0.94 → 0.40 → 0.37 → 0.85** vol points from the 5–10 day bucket outward.
Diagnosing that correctly rather than tuning it away is the point.

Feller is reported, never imposed. Equity index surfaces violate it essentially always, and the
model stays well posed — the variance process still has a unique non-negative solution, only strict
positivity fails, and the Euler scheme floors variance at zero anyway.

![Heston versus market smiles](results/g3d_heston_smiles.png)

---

## Phase 4 — Greeks and diagnostics

**Gate 4: 6 PASS · 2 REPORT · 0 FAIL** — [`results/gate4_checks.csv`](results/gate4_checks.csv).

Black-76 Greeks in closed form against central finite differences over a grid of maturities,
volatilities and strikes:

| Greek | median relative error | worst cell | cells compared / excluded |
|---|---|---|---|
| delta | **6.4e-8** | 1.1e-4 | 324 / 54 |
| gamma | **1.2e-6** | 1.6e-3 | 318 / 60 |
| vega | **9.6e-8** | 9.2e-5 | 306 / 72 |
| theta | **4.0e-9** | 3.0e-6 | 302 / 76 |

Two things make this a real check rather than a tautology. First, **cells are excluded where the
Greek itself is negligible**, and the exclusion count is published: at σ=0.375, k=−0.53, T=0.05 the
vega is 1.1e-8 against a price of 40.1, so the two bumped prices agree to sixteen significant
figures and their difference is pure rounding — h=1e-4 reproduces the closed form to five digits
while h=1e-6 does not. Second, the gate is the **median** cell with the maximum reported, because a
central difference carries its own O(h²) truncation error which for the most convex cells exceeds
the formula error being tested.

Theta is defined in forward space — `−∂V/∂T` at fixed `F` and `D`, with deliberately no `r·V` carry
term, since in this parameterisation `r` enters only through `D` and a carry term would
double-count what rho measures. Adding one produced a 2.9% median discrepancy against the finite
difference; removing it gives 4.0e-9.

Heston delta and gamma come from central differences on the COS pricer: put delta lands in
[−0.993, −0.002] and gamma is everywhere positive (minimum 6.8e-7), a negative value anywhere
implying a negative density.

![Greeks](results/g4a_greeks.png)
![Residuals across the term structure](results/g4b_residuals.png)

### Tests

42 tests, stdlib `unittest`, no install required:

```bash
python -m unittest discover tests -v     # 42 tests, all passing
```

The ones that matter are the **positive controls** — tests that assert a check *fails* on known-bad
input, because a test that can only pass tells you nothing about whether it can detect anything:

- `g(k) < 0` for a deliberately arbitrageable SVI slice, and its density integral away from 1
- the naive `g₁` Heston CF failing the branch-continuity test the `g₂` form passes
- a short-dated slice with realistic settlement noise reporting its rate as *not* identified
- the antithetic standard error differing from the naive per-path figure
- the implied-vol inverter labelling quotes it cannot invert rather than returning a root
- the forward estimator recovering `F` to under 25 bps with a fifth of the strikes corrupted

---

## Method notes

**Conventions.** Log-forward moneyness `k = ln(K/F)`; total variance `w = σ²T`; ACT/365F; vol
reported in vol points (`100 × σ`). `scipy.special.ndtr` throughout rather than
`scipy.stats.norm.cdf`, which is roughly two orders of magnitude slower over a strike × expiry grid.

**Implied volatility inversion.** Vectorised Newton from a Brenner–Subrahmanyam seed with a
maintained bracket, falling back to scalar Brent per element. Convergence is judged **in sigma
space**, not price space: `|ΔPrice| / vega` is the implied error in sigma, and an absolute price
tolerance is not equivalent — for a deep out-of-the-money option worth 1e-20 a wide band of
volatilities produces the same double, so a price-space test "converges" on a meaningless answer.
Where vega falls below a floor the quote simply does not determine a volatility, and the inverter
returns a status saying so rather than a number. Round-trip accuracy over a
`σ ∈ [0.02, 2] × k ∈ [−1, 1] × T ∈ [0.01, 2]` grid is 8e-9 at market scale.

**A bug worth recording.** The forward solver originally evaluated its objective at a bracket
endpoint where no put was invertible — every put sat below its intrinsic value `D(K−F)` — so the
weighted average divided by a zero weight-sum and returned `0.0`, which is exactly the root the
solver was hunting. It reported a forward 300 bps below the futures settle with a tight 2.3 bps
dispersion: self-consistent, precise, and wrong. The objective now returns NaN when it has no data,
drops individual uninvertible strikes rather than vetoing the evaluation, and widens its bracket
adaptively from the seed. Requiring every strike to be invertible was itself too brittle —
settlement marks are internally inconsistent by about a basis point, being rounded to a 0.05 tick,
so a single stale deep-in-the-money quote could otherwise exclude the true forward from the search
interval entirely.

---

## Running it

Requires Python 3.12 with `numpy`, `pandas`, `scipy`, `matplotlib`, `requests`. No other
dependencies.

```bash
# Fetch the panel (~70 MB, throttled to NSE's conventional 3 req/s; one-time, then cached)
python -c "from src import config as cfg, data_io as io; s=io.nse_session(); io.discover_trading_days(cfg.N_TRADING_DAYS, cfg.END_DATE, s)"

python -m src.pipeline --gate 1     # data path, forwards, implied-vol inversion   (~4 min)
python -m src.pipeline --gate 2     # SVI slices, SSVI, both arbitrage conditions  (~12 min)
python -m src.pipeline --gate 3     # Heston CF, COS, Monte Carlo, calibration     (~15 min)
python -m src.pipeline --gate 4     # Greeks, residuals, results summary           (~1 min)

python -m unittest discover tests -v
```

`--reuse` re-adjudicates a gate's check register from cached fits and calibrations without redoing
the expensive numerics (gates 2 and 3, seconds instead of minutes). `--quick` skips the
rate-invariance sweep in gate 1. Re-runs on a warm cache make no network calls and verify every
file against its sha256 in `data/raw/manifest.csv`.

Each gate is a hard stop: it prints its tables, writes `results/gate{n}_checks.csv`, and nothing
downstream runs until those checks have been read. A surface fitted to a broken forward is worse
than no surface, because it looks fine.

---

## Limitations

These are properties of the data and are not worked around anywhere in the pipeline.

- **Settlement prices, not quotes.** No bid/ask, so no spread-based liquidity measure and no way to
  weight a quote by its tightness. F8 is a proxy, not a substitute.
- **One mark per day.** No intraday information; every result is a daily cross-section.
- **Exchange theoretical marks are pervasive** (37.8% of listed strikes) and are excluded rather
  than modelled.
- **The rate is not identified per expiry**, and only net carry `r − q` is identified at all.
- **60 trading days** is a short panel. Any statement about time-series behaviour is descriptive;
  no significance claim is made anywhere.
- **BANKNIFTY has monthly expiries only** since the SEBI weekly-derivatives change effective
  2024-11-20, so it yields 2–3 usable slices per date against NIFTY's 4–6. NIFTY is the primary
  symbol throughout; BANKNIFTY is carried as a secondary robustness check.
- **All NSE F&O expiries moved from Thursday to Tuesday** effective 2025-09-01, which is visible in
  the expiry calendar and is derived from the data rather than assumed.
- **SVI's asymptotic wing slope is not identified** by quotes spanning only +/-10% moneyness: 79% of
  slices sit on Lee's bound. The in-sample fit is unaffected, but the extrapolated wings and the far
  tails of the implied density should not be used.
- **Per-slice SVI is not globally arbitrage-free**: 1.3% of slices retain a butterfly violation and
  5.6% of maturity pairs a calendar violation, both small and both flagged. SSVI is free of both by
  construction, at a measured cost of 3.75x the fit error.
- **The Euler Monte Carlo bias is bounded, not measured** - it sits below the sampling noise floor
  at 40,000 paths. Andersen's QE scheme would resolve it.
- **Heston fits the shortest maturities worst** (1.36 vs 0.87 vol points), a structural limitation
  of a pure diffusion rather than a calibration failure.

---

## Repository layout

```
src/
  config.py       every threshold, frozen once and justified in comments
  data_io.py      UDiFF fetch, sha256 manifest, unit resolution, liquidity funnel
  bsm.py          Black-76 on the forward, vectorised implied-vol inversion
  forwards.py     parity forward, rate confidence intervals, carry, invariance sweep
  svi.py          raw SVI, Gatheral g(k), quasi-explicit calibration, calendar check
  ssvi.py         global SSVI, exact reduction to SVI, arbitrage-free by construction
  surface.py      assembly, linear-in-variance interpolation, surface-level arb scan
  heston.py       branch-correct characteristic function + Lewis quadrature reference
  cos.py          Fang-Oosterlee COS pricer, vectorised over strikes
  mc.py           exact-terminal BSM MC and full-truncation Euler Heston MC
  heston_calib.py calibration to market implied vols, with basin dispersion
  greeks.py       closed-form and finite-difference Greeks
  validation.py   the check register - the only source of numbers quoted anywhere
  plots.py        figures
  pipeline.py     gate runners
tests/            42 stdlib unittest tests, including positive controls
results/          check registers, tables and figures for each gate
data/raw/         raw exchange downloads (not committed) + manifest.csv (committed)
```
