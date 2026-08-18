"""Tests for the surface layer: SVI, SSVI, forwards and Greeks.

Positive controls are the point. Several of these assert that a check FAILS on
input known to be bad, because an arbitrage test that cannot fail is not a test.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src import bsm, forwards, greeks, ssvi, surface, svi


class TestSVI(unittest.TestCase):

    def setUp(self):
        self.p = svi.SVIParams(a=0.02, b=0.12, rho=-0.55, m=0.02, sigma=0.10)
        self.k = np.linspace(-0.35, 0.35, 61)
        self.T = 0.25

    def test_derivatives_match_finite_difference(self):
        h = 1e-6
        d1 = (self.p.w(self.k + h) - self.p.w(self.k - h)) / (2 * h)
        d2 = (self.p.w(self.k + h) - 2 * self.p.w(self.k) + self.p.w(self.k - h)) / h ** 2
        np.testing.assert_allclose(self.p.dw(self.k), d1, rtol=1e-6)
        np.testing.assert_allclose(self.p.d2w(self.k), d2, rtol=1e-3)

    def test_no_butterfly_for_good_parameters(self):
        g, _ = svi.min_g(self.p, self.k)
        self.assertGreaterEqual(g, 0.0)

    def test_butterfly_detector_fires_on_bad_parameters(self):
        """POSITIVE CONTROL: a slice known to admit butterfly arbitrage.

        Without this, 'g >= 0 everywhere' could be passing because g is
        computed wrongly and is always positive.
        """
        bad = svi.SVIParams(a=0.001, b=0.90, rho=-0.95, m=0.0, sigma=0.02)
        g, _ = svi.min_g(bad, self.k)
        self.assertLess(g, 0.0)

    def test_density_integrates_to_one(self):
        for p in (self.p,
                  svi.SVIParams(0.04, 0.20, -0.30, 0.00, 0.20),
                  svi.SVIParams(0.0004, 0.010, -0.60, 0.01, 0.05)):
            self.assertAlmostEqual(svi.density_integral(p), 1.0, places=4)

    def test_density_integral_detects_a_bad_slice(self):
        """The independent check must also fail where g < 0."""
        bad = svi.SVIParams(a=0.001, b=0.90, rho=-0.95, m=0.0, sigma=0.02)
        self.assertGreater(abs(svi.density_integral(bad) - 1.0), 1e-2)

    def test_recovers_synthetic_parameters(self):
        iv = self.p.iv(self.k, self.T)
        fit, info = svi.fit_svi_slice(self.k, iv, self.T)
        self.assertLess(info["rmse_volpts"], 1e-4)
        for name in ("a", "b", "rho", "m", "sigma"):
            self.assertAlmostEqual(getattr(fit, name), getattr(self.p, name), places=4)

    def test_jw_is_finite_for_a_sane_slice(self):
        jw = self.p.jw(self.T)
        self.assertTrue(all(np.isfinite(v) for v in jw.values()))
        self.assertAlmostEqual(jw["v_t"], self.p.w(0.0) / self.T, places=12)


class TestSSVI(unittest.TestCase):

    def setUp(self):
        self.p = ssvi.SSVIParams(rho=-0.6, eta=0.9, gamma=0.4,
                                 thetas=(0.004, 0.010, 0.022), Ts=(0.02, 0.06, 0.15))
        self.k = np.linspace(-0.4, 0.4, 101)

    def test_maps_exactly_to_raw_svi(self):
        """Every SSVI slice IS a raw SVI slice; the mapping must be exact."""
        for j in range(len(self.p.thetas)):
            a = self.p.w(self.k, self.p.thetas[j])
            b = self.p.to_svi(j).w(self.k)
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-15)

    def test_eta_constraint_implies_no_butterfly(self):
        """eta*(1+|rho|) <= 2 must be sufficient for g >= 0, on random draws."""
        rng = np.random.default_rng(7)
        worst = np.inf
        for _ in range(200):
            rho = float(rng.uniform(-0.95, 0.95))
            eta = float(rng.uniform(0.05, 2.0 / (1 + abs(rho))))
            gam = float(rng.uniform(0.01, 0.5))
            th = np.sort(rng.uniform(0.001, 0.3, 3))
            q = ssvi.SSVIParams(rho, eta, gam, tuple(th), (0.02, 0.1, 0.5))
            for j in range(3):
                worst = min(worst, svi.min_g(q.to_svi(j), self.k)[0])
        self.assertGreaterEqual(worst, -1e-10)

    def test_theta_is_monotone_by_construction(self):
        """The parameterisation must make a calendar violation inexpressible."""
        rng = np.random.default_rng(1)
        for _ in range(200):
            u = rng.uniform(-25, 5, 6)
            th = ssvi._theta_from_u(u)
            self.assertTrue(np.all(np.diff(th) >= 0))

    def test_calendar_condition_holds(self):
        for j in range(len(self.p.thetas) - 1):
            dw = self.p.w(self.k, self.p.thetas[j + 1]) - self.p.w(self.k, self.p.thetas[j])
            self.assertGreaterEqual(float(np.min(dw)), 0.0)

    def test_lee_bound_agrees_with_svi_convention(self):
        """b*(1+|rho|) < 2 must follow from eta*(1+|rho|) <= 2."""
        for j in range(len(self.p.thetas)):
            q = self.p.to_svi(j)
            self.assertLess(q.b * (1 + abs(q.rho)), 2.0)

    def test_pava_returns_a_monotone_sequence(self):
        y = np.array([0.03, 0.01, 0.02, 0.05, 0.04])
        z = ssvi._pava(y)
        self.assertEqual(len(z), len(y))
        self.assertTrue(np.all(np.diff(z) >= -1e-12))


class TestSurfaceInterpolation(unittest.TestCase):

    def test_linear_in_total_variance_preserves_calendar_order(self):
        """Interpolating in w cannot manufacture a calendar arbitrage.

        This is the structural reason for interpolating total variance rather
        than volatility, so it is worth asserting rather than assuming.
        """
        p1 = svi.SVIParams(0.004, 0.05, -0.4, 0.0, 0.08)
        p2 = svi.SVIParams(0.010, 0.07, -0.4, 0.0, 0.08)
        fw = pd.DataFrame({"slice_id": ["a", "b"], "T": [0.05, 0.20],
                           "F": [100.0, 100.0], "D": [1.0, 1.0],
                           "expiry": pd.to_datetime(["2026-01-01", "2026-03-01"])})
        s = surface.build_surface({"a": p1, "b": p2}, fw, kind="svi")
        k = np.linspace(-0.2, 0.2, 41)
        Ts = np.linspace(0.05, 0.20, 25)
        W = np.array([s.w(k, t) for t in Ts])
        self.assertGreaterEqual(float(np.min(np.diff(W, axis=0))), -1e-12)

    def test_extrapolation_is_flagged(self):
        p1 = svi.SVIParams(0.004, 0.05, -0.4, 0.0, 0.08)
        fw = pd.DataFrame({"slice_id": ["a"], "T": [0.05], "F": [100.0], "D": [1.0],
                           "expiry": pd.to_datetime(["2026-01-01"])})
        s = surface.build_surface({"a": p1}, fw, kind="svi")
        self.assertTrue(s.is_extrapolated(0.5))
        self.assertFalse(s.is_extrapolated(0.05))


class TestForwards(unittest.TestCase):
    """Synthetic chains where the true forward is known by construction."""

    def _chain(self, F=24000.0, T=0.08, r=0.065, sigma=0.13, n=41, corrupt=0):
        D = float(np.exp(-r * T))
        K = np.round(F * np.exp(np.linspace(-0.09, 0.09, n)) / 50) * 50
        C = bsm.black76(F, K, T, sigma, D, "CE")
        P = bsm.black76(F, K, T, sigma, D, "PE")
        if corrupt:
            rng = np.random.default_rng(5)
            idx = rng.choice(n, size=corrupt, replace=False)
            # Stale marks: a few strikes quoted several percent away.
            C = np.asarray(C, float).copy()
            C[idx] *= 1 + rng.uniform(-0.05, 0.05, corrupt)
        pairs = pd.DataFrame({"strike": K, "C": np.asarray(C, float),
                              "P": np.asarray(P, float),
                              "oi": np.full(n, 1e5), "volume": np.full(n, 1e4)})
        return pairs, D, T, F

    def test_recovers_the_forward_exactly_on_clean_data(self):
        pairs, D, T, F = self._chain()
        psf = forwards.per_strike_forwards(pairs, D)
        fit = forwards.solve_forward(pairs, T, D, float(psf["F_j"].median()))
        self.assertLess(abs(fit["F"] - F) / F * 1e4, 0.5)     # under 0.5 bps

    def test_is_robust_to_stale_marks(self):
        """A fifth of the strikes corrupted must not move the forward much."""
        pairs, D, T, F = self._chain(corrupt=8)
        psf = forwards.per_strike_forwards(pairs, D)
        fit = forwards.solve_forward(pairs, T, D, float(psf["F_j"].median()))
        self.assertLess(abs(fit["F"] - F) / F * 1e4, 25.0)    # under 25 bps

    def test_objective_is_monotone_in_the_forward(self):
        """sigma_call - sigma_put is strictly decreasing in F, so the root is unique."""
        pairs, D, T, F = self._chain()
        K = pairs["strike"].to_numpy(float)
        C = pairs["C"].to_numpy(float)
        P = pairs["P"].to_numpy(float)
        gaps = []
        for f in F * np.array([0.995, 0.998, 1.0, 1.002, 1.005]):
            ivc, ivp, ok = forwards._iv_gap(f, K, C, P, T, D)
            gaps.append(float(np.nanmean((ivc - ivp)[ok])))
        self.assertTrue(np.all(np.diff(gaps) < 0))

    def test_per_expiry_rate_is_reported_as_unidentified_on_short_maturity(self):
        """POSITIVE CONTROL for the non-identification finding.

        With realistic settlement noise on a short-dated slice, the rate's
        confidence interval must come out too wide to call identified. If this
        ever passes as 'identified', the CI machinery is wrong.
        """
        pairs, D, T, F = self._chain(T=0.02, n=41)
        rng = np.random.default_rng(2)
        # Noise at the scale actually measured on the panel: the median parity
        # residual is 1.4 bps of a 24,000 forward, i.e. a few rupees.
        noise = rng.normal(0, 5.0, len(pairs))
        pairs["C"] = pairs["C"] + noise
        out = forwards.per_expiry_rate(pairs, 0.02)
        self.assertFalse(out["r_identified"])
        self.assertGreater((out["r_ci_hi"] - out["r_ci_lo"]) / 2, 0.02)


class TestGreeks(unittest.TestCase):

    def test_black76_greeks_match_finite_difference(self):
        a = greeks.bsm_agreement(Ts=(0.08, 0.25), sigmas=(0.12, 0.25))
        for g, tol in (("delta", 1e-4), ("vega", 1e-4), ("theta", 1e-4), ("gamma", 1e-2)):
            sub = a[a["greek"] == g]
            self.assertGreater(len(sub), 0)
            self.assertLess(float(sub["max_rel_err"].max()), tol, msg=f"{g} disagrees")

    def test_delta_conventions_differ_by_the_forward_ratio(self):
        F, S, K, T, D = 24500.0, 24000.0, 24500.0, 0.2, 0.99
        g = greeks.black76_greeks(F, K, T, 0.15, D, "CE", S=S)
        np.testing.assert_allclose(g["spot_delta"], g["fwd_delta"] * (F / S), rtol=1e-12)

    def test_gamma_is_non_negative(self):
        F = 24000.0
        K = F * np.exp(np.linspace(-0.3, 0.3, 41))
        g = greeks.black76_greeks(F, K, 0.15, 0.18, 0.99, "CE")
        self.assertTrue(np.all(g["gamma_F"] >= 0))


if __name__ == "__main__":
    unittest.main()
