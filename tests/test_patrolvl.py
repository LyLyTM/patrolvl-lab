import unittest
from fractions import Fraction

import patrolvl_lab as p


class TestCallsAndSpeed(unittest.TestCase):
    def test_call_remaining(self):
        self.assertEqual(p.call_remaining(), Fraction(509, 2500))

    def test_naive_anchor_floor(self):
        self.assertEqual(p.naive_anchor_remaining(), Fraction(1, 5))

    def test_excess_over_naive(self):
        # 20.36% observed vs 20% naive: +0.36 points of dense calls
        self.assertEqual(p.excess_over_naive(), Fraction(9, 2500))

    def test_time_remaining(self):
        self.assertEqual(p.time_remaining(), Fraction(100, 489))

    def test_call_only_cap_above_observed_speedup(self):
        self.assertGreater(p.call_only_speedup_cap(), p.SPEEDUP)
        self.assertAlmostEqual(float(p.call_only_speedup_cap()), 4.9116, places=3)

    def test_implied_dense_tick(self):
        t = p.implied_dense_tick_ms()
        self.assertTrue(Fraction(400) < t < Fraction(600))
        # round-trip: model mean reproduces the speedup exactly
        c = p.call_remaining()
        mean = c * t + (1 - c) * p.SKIPPED_MS
        self.assertEqual(t / mean, p.SPEEDUP)

    def test_calls_per_hour(self):
        calls, skipped = p.calls_per_hour()
        self.assertEqual(calls + skipped, 3600)
        self.assertAlmostEqual(float(calls), 732.96, places=2)

    def test_skipped_compute_small(self):
        self.assertLess(p.skipped_compute_s_per_hour(), Fraction(2))


class TestGains(unittest.TestCase):
    def test_gain_ratio(self):
        self.assertEqual(p.GAIN_SHANGHAI / p.GAIN_UCF, Fraction(577, 165))

    def test_ci_disjoint(self):
        self.assertLess(p.CI_UCF[1], p.CI_SHANGHAI[0])
        self.assertEqual(p.CI_SHANGHAI[0] - p.CI_UCF[1], Fraction(118, 100))

    def test_ci_widths(self):
        self.assertEqual(p.ci_width(p.CI_UCF), Fraction(396, 100))
        self.assertEqual(p.ci_width(p.CI_SHANGHAI), Fraction(1027, 100))

    def test_ci_excludes_zero(self):
        self.assertGreater(p.CI_UCF[0], 0)
        self.assertGreater(p.CI_SHANGHAI[0], 0)

    def test_gain_split_ucf(self):
        cross, intra = p.gain_split(p.GAIN_UCF)
        self.assertEqual(cross + intra, p.GAIN_UCF)
        self.assertAlmostEqual(float(cross), 2.673, places=3)

    def test_gain_split_shanghai(self):
        cross, intra = p.gain_split(p.GAIN_SHANGHAI)
        self.assertAlmostEqual(float(cross), 9.3474, places=4)
        self.assertAlmostEqual(float(intra), 2.1926, places=4)

    def test_baseline_ceilings(self):
        self.assertEqual(p.baseline_ceiling(p.GAIN_UCF), Fraction(967, 10))
        self.assertEqual(p.baseline_ceiling(p.GAIN_SHANGHAI), Fraction(4423, 50))


class TestQA(unittest.TestCase):
    def test_unique_correct_count(self):
        self.assertEqual(p.qa_correct_candidates(), [449])

    def test_wilson_contains_point(self):
        lo, hi = p.wilson(449, 512)
        self.assertLess(lo, 449 / 512)
        self.assertGreater(hi, 449 / 512)
        self.assertTrue(0.84 < lo < 0.85)
        self.assertTrue(0.90 < hi < 0.91)


class TestStructure(unittest.TestCase):
    def test_param_ratio(self):
        self.assertGreater(p.param_ratio(), 500_000)
        self.assertLess(p.param_ratio(), 650_000)

    def test_tiles(self):
        self.assertEqual(p.TILES, 64)

    def test_intra_pair_fraction_shrinks_with_run(self):
        # longer anomalous runs put relatively fewer pos-neg pairs in-block
        short = p.intra_pair_fraction(5, 5)
        long = p.intra_pair_fraction(5, 50)
        self.assertGreater(short, long)
        self.assertLess(short, Fraction(1, 10))

    def test_max_intra_gain_below_published_intra_share(self):
        # toy ceiling for a 5 s run in a 600 s video vs 19% of +3.30
        ceiling = p.max_intra_gain_points(5, 5)
        _, intra = p.gain_split(p.GAIN_UCF)
        self.assertLess(ceiling, intra)
        self.assertLess(ceiling, Fraction(1, 4))

    def test_rounding_interval(self):
        lo, hi = p.rounding_interval(Fraction(7964, 100))
        self.assertEqual(hi - lo, Fraction(1, 100))


if __name__ == "__main__":
    unittest.main()
