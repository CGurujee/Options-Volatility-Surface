"""Tests for the pricing engines: Black-76, the Heston CF, COS, and Monte Carlo.

Stdlib unittest so the suite runs with no install:

    python -m unittest discover tests -v

The tests that matter most here are the POSITIVE CONTROLS -- the ones that assert
a check fails on known-bad input. A test that only ever passes cannot tell you
whether it is capable of failing.
"""

from __future__ import annotations

import unittest

import numpy as np

from src import bsm, cos, mc
from src import heston as H


class TestBlack76(unittest.TestCase):

    def setUp(self):
        self.F, self.D, self.T = 24000.0, 0.985, 0.25
        self.K = self.F * np.exp(np.linspace(-0.3, 0.3, 25))

    def test_put_call_parity(self):
        c = bsm.black76(self.F, self.K, self.T, 0.18, self.D, "CE")
        p = bsm.black76(self.F, self.K, self.T, 0.18, self.D, "PE")
        np.testing.assert_allclose(c - p, self.D * (self.F - self.K), atol=1e-9)

    def test_implied_vol_round_trip(self):
        for sigma in (0.05, 0.15, 0.40, 1.0):
            px = bsm.black76(self.F, self.K, self.T, sigma, self.D, "PE")
            iv, st = bsm.implied_vol(px, self.F, self.K, self.T, self.D, "PE")
            ok = st <= 1
            self.assertGreater(ok.sum(), 0)
            self.assertLess(float(np.max(np.abs(iv[ok] - sigma))), 1e-7)

    def test_unidentifiable_quotes_are_labelled_not_guessed(self):
        """Where vega collapses, the price does not determine a volatility.

        The inverter must say so rather than return whatever root a solver
        happened to land on.
        """
        K = self.F * np.exp(np.array([4.0, 5.0]))       # absurdly far out
        px = bsm.black76(self.F, K, 0.01, 0.10, self.D, "CE")
        _, st = bsm.implied_vol(px, self.F, K, 0.01, self.D, "CE", bound_eps=0.0)
        self.assertTrue(np.all(st != bsm.IV_OK_NEWTON))

    def test_intrinsic_at_zero_vol_and_zero_time(self):
        for T, sigma in ((0.0, 0.2), (0.25, 0.0)):
            v = bsm.black76(self.F, self.K, T, sigma, 1.0, "CE")
            np.testing.assert_allclose(v, np.maximum(self.F - self.K, 0.0), atol=1e-12)

    def test_price_is_monotone_in_vol(self):
        lo = bsm.black76(self.F, self.K, self.T, 0.10, self.D, "PE")
        hi = bsm.black76(self.F, self.K, self.T, 0.30, self.D, "PE")
        self.assertTrue(np.all(hi >= lo - 1e-12))


class TestHestonCF(unittest.TestCase):

    def setUp(self):
        self.ps = [H.HestonParams(0.04, 1.5, 0.05, 0.6, -0.7),
                   H.HestonParams(0.09, 0.3, 0.10, 1.5, -0.8)]

    def test_phi_at_zero_is_one(self):
        for p in self.ps:
            self.assertAlmostEqual(abs(H.cf_heston(np.array([0.0]), 0.3, p)[0] - 1.0), 0.0, places=12)

    def test_martingale_identity(self):
        """phi(-i) = E[S_T]/F = 1. Free, and it catches a mis-normalised CF."""
        for p in self.ps:
            for T in (0.05, 0.5, 2.0):
                self.assertLess(H.martingale_error(T, p), 1e-10)

    def test_conjugate_symmetry(self):
        u = np.linspace(0.1, 50, 200)
        for p in self.ps:
            a = H.cf_heston(u, 0.4, p)
            b = H.cf_heston(-u, 0.4, p)
            np.testing.assert_allclose(a, np.conj(b), rtol=1e-10, atol=1e-12)

    def test_modulus_bounded_by_one(self):
        u = np.linspace(0.0, 100, 500)
        for p in self.ps:
            self.assertLessEqual(float(np.max(np.abs(H.cf_heston(u, 0.4, p)))), 1.0 + 1e-10)

    def test_branch_continuity_and_positive_control(self):
        """The little Heston trap, plus proof the test can detect it.

        The g2 form must be continuous at long maturity and high vol-of-vol; the
        naive g1 form must NOT be. Without the second assertion the first is
        just a test that happens to pass.
        """
        trap = H.HestonParams(0.09, 0.3, 0.10, 1.5, -0.8)
        good = H.branch_continuity(3.0, trap, trap=True)
        bad = H.branch_continuity(3.0, trap, trap=False)
        self.assertLess(good, 0.05)
        self.assertGreater(bad, 0.05)


class TestCOS(unittest.TestCase):

    def setUp(self):
        self.F, self.D, self.T = 24000.0, 0.985, 0.25
        self.K = self.F * np.exp(np.linspace(-0.25, 0.25, 21))
        self.p = H.HestonParams(0.04, 1.5, 0.045, 0.6, -0.7)

    def test_cos_machinery_against_black76(self):
        """Feeding COS a known CF must reproduce the analytic price exactly."""
        for cp in ("CE", "PE"):
            a = cos.cos_price_gbm(self.F, self.K, self.T, self.D, cp, 0.20)
            b = bsm.black76(self.F, self.K, self.T, 0.20, self.D, cp)
            self.assertLess(float(np.max(np.abs(a - b))) / self.F, 1e-11)

    def test_heston_degenerates_to_black76(self):
        """As vol-of-vol vanishes, Heston must become Black-76.

        Tested at xi = 1e-4 rather than a smaller value: the CF carries xi^2 in
        its denominators, so below roughly 1e-4 this measures double precision
        rather than the model.
        """
        p = H.HestonParams(0.04, 1.0, 0.04, H.XI_DEGENERATE, 0.0)
        px = cos.cos_price_heston(self.F, self.K, self.T, self.D, "PE", p)
        iv, st = bsm.implied_vol(px, self.F, self.K, self.T, self.D, "PE", bound_eps=0.0)
        ok = st <= 1
        self.assertLess(float(np.max(np.abs(iv[ok] - 0.20))) * 100, 1e-3)

    def test_against_independent_quadrature(self):
        """COS against Lewis quadrature: two genuinely different numerical routes."""
        q = H.heston_price_quad(self.F, self.K, self.T, self.D, "PE", self.p)
        c = cos.cos_price_heston(self.F, self.K, self.T, self.D, "PE", self.p)
        self.assertLess(float(np.max(np.abs(c - q))) / self.F, 1e-7)

    def test_put_call_parity(self):
        c = cos.cos_price_heston(self.F, self.K, self.T, self.D, "CE", self.p)
        p = cos.cos_price_heston(self.F, self.K, self.T, self.D, "PE", self.p)
        self.assertLess(float(np.max(np.abs((c - p) - self.D * (self.F - self.K)))) / self.F, 1e-12)

    def test_truncation_width_stability(self):
        """Stability in L is what validates the truncation empirically.

        The residual spread is 2.6e-6 of the forward and does not shrink with N,
        so it is domain truncation (a wider interval captures a little more of
        the density tail) rather than series truncation. At 0.0006 bps it is far
        below the Monte Carlo error the pricer is checked against.
        """
        ref = cos.cos_price_heston(self.F, self.K, self.T, self.D, "PE", self.p, L=12.0)
        for L in (8.0, 10.0, 16.0, 24.0):
            v = cos.cos_price_heston(self.F, self.K, self.T, self.D, "PE", self.p, L=L)
            self.assertLess(float(np.max(np.abs(v - ref))) / self.F, 1e-5)

    def test_prices_are_decreasing_in_strike_for_calls(self):
        c = cos.cos_price_heston(self.F, self.K, self.T, self.D, "CE", self.p)
        self.assertTrue(np.all(np.diff(c) <= 1e-9))


class TestMonteCarlo(unittest.TestCase):

    def test_bsm_mc_matches_closed_form(self):
        F, D, T = 24000.0, 0.985, 0.25
        K = F * np.exp(np.linspace(-0.1, 0.1, 5))
        r = mc.mc_bsm(F, K, T, D, "PE", 0.20, n_pairs=40_000, seed=7)
        self.assertTrue(np.all(np.abs(r["z"]) < 4.0))

    def test_antithetic_standard_error_uses_pairs_not_paths(self):
        """The independent unit under antithetic sampling is the PAIR.

        Computing the standard error over paths understates it by up to sqrt(2),
        which would silently inflate every cross-engine agreement claim. This
        asserts the estimator reduces to pair means first.
        """
        rng = np.random.default_rng(3)
        pairs = rng.standard_normal((2, 5000)) + 1.0
        price, se = mc._summarise(pairs, 1.0)
        m = pairs.mean(axis=0)
        self.assertAlmostEqual(price, float(m.mean()), places=12)
        self.assertAlmostEqual(se, float(m.std(ddof=1) / np.sqrt(len(m))), places=12)
        # And it must differ from the naive per-path standard error.
        naive = float(pairs.ravel().std(ddof=1) / np.sqrt(pairs.size))
        self.assertNotAlmostEqual(se, naive, places=6)

    def test_heston_mc_martingale(self):
        p = H.HestonParams(0.04, 1.5, 0.045, 0.6, -0.7)
        F, D, T = 24000.0, 0.985, 0.25
        m = mc.mc_heston_euler(F, np.array([F]), T, D, "PE", p, n_pairs=20_000, seed=11)
        err = abs(float(m["martingale_err"].iloc[0]))
        se = float(m["martingale_se"].iloc[0])
        self.assertLess(err, 5 * se + 1e-4)

    def test_agreement_stats_shape(self):
        import pandas as pd
        df = pd.DataFrame({"z": [0.1, -0.3, 1.2], "diff_bps": [1.0, -2.0, 0.5],
                           "se_bps": [1.0, 1.0, 1.0]})
        st = mc.agreement_stats(df)
        self.assertEqual(st["n"], 3)
        self.assertGreater(st["chi2_p"], 0.0)


if __name__ == "__main__":
    unittest.main()
