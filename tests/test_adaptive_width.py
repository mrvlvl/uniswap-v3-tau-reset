import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tau_reset.adaptive import (
    AdaptivePortfolio, BufferedWidthPortfolio, BufferedWidthRule, HOUR, WidthRule, range_levels,
)
from tau_reset.chain import utc
from tau_reset.replay import Q96
from tau_reset.simulate import DAY, Headers, run
from tau_reset.strategy import Settings
from tau_reset.volatility import Forecast, Garch, STEP, candle_closes, fit, garch_forecast, log_returns, realized


def swap(block, time, p, log=0):
    sqrt = int(Q96 * 1_000_000 / math.sqrt(p))
    tick = math.floor(math.log(1e12 / p) / math.log1p(0.0001))
    return [block, log, time, "swap", sqrt, tick, 0, []]


class ForecastTests(unittest.TestCase):
    def test_completed_candles_and_realized_variance(self):
        rows = [swap(10, STEP - 1, 2000), swap(11, STEP, 3000), swap(12, 4 * STEP, 2500)]
        closes = list(candle_closes(rows, 0, 5 * STEP, rows[0][4]))
        np.testing.assert_allclose(closes, [2000, 3000, 3000, 3000, 2500])
        returns = Forecast(STEP, np.full(290, 0.01))
        estimate = realized(returns)
        with self.assertRaises(ValueError):
            estimate.at(288 * STEP - 1)
        close, sigma = estimate.at(288 * STEP + 11)
        self.assertEqual(close, 288 * STEP)
        self.assertAlmostEqual(sigma, 0.5 * math.sqrt(288 * 0.01**2))

    def test_garch_horizon_and_frozen_filter(self):
        model = Garch(0.08, 0.10, 0.82)
        variance = 1.4
        expected = 0.0
        for _ in range(72):
            expected += variance
            variance = model.omega + (model.alpha + model.beta) * variance
        self.assertAlmostEqual(model.horizon(1.4), math.sqrt(expected) / 100)
        simulated = np.random.default_rng(42).standard_normal(61 * 288) / 100
        for index in range(1, len(simulated)):
            simulated[index] *= math.sqrt(0.8 + (simulated[index - 1] * 100)**2 * 0.2)
        returns = Forecast(STEP, simulated)
        cutoff = 60 * DAY
        actual_model, _, diagnostics = fit((simulated[:60 * 288] * 100)**2)
        self.assertEqual(diagnostics["status"], "converged")
        self.assertLess(actual_model.alpha + actual_model.beta, 1)
        a, fits_a = garch_forecast(returns, realized(returns), [cutoff], cutoff + DAY, require_full=True)
        changed = Forecast(STEP, np.r_[simulated[:60 * 288 + 1], simulated[60 * 288 + 1:] * 2])
        b, fits_b = garch_forecast(changed, realized(changed), [cutoff], cutoff + DAY, require_full=True)
        self.assertEqual(fits_a, fits_b)
        self.assertEqual(fits_a[0]["observations"], 60 * 288)
        self.assertEqual(a.at(cutoff + STEP), b.at(cutoff + STEP))
        self.assertNotEqual(a.at(cutoff + 2 * STEP), b.at(cutoff + 2 * STEP))

    def test_garch_failure_on_test_uses_simple_forecast(self):
        returns = Forecast(STEP, np.full(61 * 288, 0.001))
        cutoff = 60 * DAY
        with patch("tau_reset.volatility.fit", return_value=(None, None, {"status": "optimizer_failed", "attempts": []})):
            rv = realized(returns)
            garch, fits = garch_forecast(returns, rv, [cutoff], cutoff + DAY, require_full=True)
        self.assertEqual(fits[0]["fallback"], "realized_volatility")
        self.assertEqual(garch.at(cutoff + STEP), rv.at(cutoff + STEP))


class AdaptiveTimelineTests(unittest.TestCase):
    start, end = "2026-02-10", "2026-02-11"
    t = utc(start)

    def simulate(self, rows, checks, forecast=None, hours=1, hysteresis=True, parameter=1, rule=None):
        journal = []
        end_block = rows[-1][0] + 1
        verified = {"initial": {"block": 0, "sqrt_price": rows[0][4], "tick": rows[0][5],
                               "reserves": [10**9, 10**18], "supply": 10**12},
                    "limits": {self.end: {"previous": {"block": end_block, "timestamp": rows[-1][2] + 12}}}}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with gzip.open(directory / "events.jsonl.gz", "wt") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")

            def factory(*args):
                portfolio = BufferedWidthPortfolio if isinstance(rule, BufferedWidthRule) else AdaptivePortfolio
                return portfolio(*args, journal=journal)

            rule = rule if rule is not None else WidthRule("test", parameter, forecast, hours, hysteresis)
            metrics, _ = run(directory, verified, [("adaptive", rule, Settings())], self.start, self.end,
                             Headers(directory / "headers.json", None), portfolio_factory=factory, checks=checks)
        return metrics["adaptive"], journal

    def test_fixed_width_without_forecast_keeps_width_and_recenters_on_exit(self):
        t = self.t
        w = math.log1p(0.025)
        rows = [swap(10, t + 12, 2500), swap(309, t + HOUR, 2510),
                swap(310, t + HOUR + 12, 2590), swap(311, t + HOUR + 24, 2550)]
        checks = [(309, -1, t + HOUR, "check", t + HOUR)]
        metrics, moves = self.simulate(rows, checks, None, hours=0, hysteresis=False, parameter=w)
        self.assertEqual([row["reason"] for row in moves], ["initial", "exit_up"])
        self.assertEqual([row["forecast_close"] for row in moves], [None, None])
        self.assertEqual([row["target_half_width"] for row in moves], [w, w])
        self.assertEqual(moves[1]["execution_block"], 311)
        self.assertAlmostEqual(moves[1]["new_center"], 2550)
        self.assertEqual(metrics["resets"], 1)

    def test_lower_price_buffer_distinguishes_funded_range_and_signal_threshold(self):
        t = self.t
        w = math.log1p(0.02)
        rows = [swap(10, t + 12, 2500), swap(11, t + 24, 2420), swap(12, t + 36, 2375),
                swap(13, t + 48, 2420), swap(14, t + 60, 2505), swap(15, t + 72, 2500)]
        metrics, moves = self.simulate(rows, (), rule=BufferedWidthRule("price_buffer", w, buffer=5))
        self.assertEqual([x["signal_block"] for x in moves], [10, 12, 14])
        self.assertEqual([x["execution_block"] for x in moves], [10, 13, 15])
        self.assertEqual([x["reason"] for x in moves], ["initial", "exit_down", "exit_up"])
        self.assertTrue(all(x["target_half_width"] == w for x in moves))
        self.assertEqual(metrics["outside_seconds"], 36)

    def test_lower_timer_restarts_after_reentry_and_upper_exit_is_immediate(self):
        t = self.t
        w = math.log1p(0.02)
        rows = [swap(10, t + 12, 2500), swap(11, t + 24, 2420), swap(36, t + 324, 2490),
                swap(37, t + 336, 2430), swap(61, t + 624, 2430), swap(62, t + 636, 2430),
                swap(63, t + 648, 2440), swap(64, t + 660, 2505), swap(65, t + 672, 2505)]
        metrics, moves = self.simulate(rows, (), rule=BufferedWidthRule("down_timer", w, buffer=5))
        self.assertEqual([x["signal_block"] for x in moves], [10, 62, 64])
        self.assertEqual([x["execution_block"] for x in moves], [10, 63, 65])
        self.assertEqual(metrics["returns_without_signal"], 1)

    def test_zero_lower_buffers_match_immediate_transfers(self):
        t = self.t
        w = math.log1p(0.02)
        rows = [swap(10, t + 12, 2500), swap(11, t + 24, 2420), swap(12, t + 36, 2430),
                swap(13, t + 48, 2505), swap(14, t + 60, 2510)]
        baseline, expected = self.simulate(rows, (), rule=WidthRule("fixed", w))
        for kind in ("price_buffer", "down_timer"):
            metrics, moves = self.simulate(rows, (), rule=BufferedWidthRule(kind, w))
            self.assertEqual(moves, expected)
            for key in ("terminal", "mdd", "outside_seconds", "move_counts"):
                self.assertEqual(metrics[key], baseline[key])

    def test_buffers_update_adaptive_width_only_at_the_transfer(self):
        t = self.t
        forecast = Forecast(t, np.array([0.020, 0.080, 0.150]))
        rows = [swap(10, t + 12, 2500), swap(33, t + 288, 2430), swap(35, t + 312, 2420),
                swap(58, t + 588, 2380), swap(59, t + 600, 2450)]
        for kind in ("price_buffer", "down_timer"):
            rule = BufferedWidthRule(kind, 1, forecast, buffer=5)
            metrics, moves = self.simulate(rows, (), rule=rule)
            self.assertEqual([row["reason"] for row in moves], ["initial", "exit_down"])
            self.assertEqual(moves[1]["signal_block"], 58)
            self.assertEqual(moves[1]["execution_block"], 59)
            self.assertEqual(moves[1]["old_lower"], moves[0]["new_lower"])
            self.assertEqual(moves[1]["old_upper"], moves[0]["new_upper"])
            self.assertEqual(moves[1]["forecast_close"], t + 300)
            self.assertEqual(moves[1]["target_half_width"], 0.080)
            self.assertAlmostEqual(moves[1]["new_center"], 2450)
            self.assertEqual(metrics["resets"], 1)

    def test_exit_uses_fresh_completed_candle_and_overrides_hourly_check(self):
        t = self.t
        rv = Forecast(t, np.array([0.02] * 12 + [0.09] + [0.05] * 3))
        # The first out-of-range swap occurs during the hourly check block.
        rows = [swap(10, t + 12, 2500), swap(309, t + HOUR, 2650), swap(310, t + HOUR + 12, 2640),
                swap(332, t + HOUR + STEP, 2400), swap(333, t + HOUR + STEP + 12, 2420)]
        checks = [(309, -1, t + HOUR, "check", t + HOUR)]
        metrics, moves = self.simulate(rows, checks, rv)
        self.assertEqual([row["reason"] for row in moves], ["initial", "exit_up", "exit_down"])
        self.assertEqual([row["execution_block"] for row in moves], [10, 310, 333])
        self.assertEqual(moves[1]["target_half_width"], 0.09)
        self.assertEqual(moves[2]["forecast_close"], t + HOUR + STEP)
        self.assertEqual(moves[2]["target_half_width"], 0.05)
        self.assertAlmostEqual(moves[2]["new_center"], 2420)
        self.assertEqual(metrics["resets"], 2)

    def test_hourly_check_without_swap_preserves_center_and_charges_costs(self):
        t = self.t
        rv = Forecast(t, np.array([0.02] * 12 + [0.04]))
        rows = [swap(10, t + 12, 2500), swap(310, t + HOUR + 12, 2510)]
        metrics, moves = self.simulate(rows, [(309, -1, t + HOUR, "check", t + HOUR)], rv)
        self.assertEqual(moves[1]["reason"], "width_expand")
        self.assertEqual(moves[1]["new_center"], moves[0]["new_center"])
        self.assertEqual(moves[1]["execution_block"], 310)
        self.assertGreater(moves[1]["costs_usdc"], 0)
        self.assertEqual(metrics["move_counts"]["width_expand"], 1)

    def test_cancel_shrink_that_would_leave_current_price_outside(self):
        t = self.t
        rv = Forecast(t, np.array([0.04] * 12 + [0.015]))
        rows = [swap(10, t + 12, 2500), swap(309, t + HOUR, 2550), swap(310, t + HOUR + 12, 2550)]
        metrics, moves = self.simulate(rows, [(309, -1, t + HOUR, "check", t + HOUR)], rv)
        self.assertEqual(len(moves), 1)
        self.assertEqual(metrics["resets"], 0)
        rows[1] = swap(309, t + HOUR, 2500)
        metrics, moves = self.simulate(rows, [(309, -1, t + HOUR, "check", t + HOUR)], rv)
        self.assertEqual(moves[1]["status"], "price_outside_at_execution")
        self.assertEqual(metrics["resets"], 0)

    def test_six_hour_check_has_no_threshold_and_skips_identical_ticks(self):
        t = self.t
        rv = Forecast(t, np.array([0.020] * 12 + [0.023] * 133))
        checks = [(309, -1, t + HOUR, "check", t + HOUR),
                  (1809, -1, t + 6 * HOUR, "check", t + 6 * HOUR),
                  (3609, -1, t + 12 * HOUR, "check", t + 12 * HOUR)]
        rows = [swap(10, t + 12, 2500), swap(310, t + HOUR + 12, 2500),
                swap(1810, t + 6 * HOUR + 12, 2500), swap(3610, t + 12 * HOUR + 12, 2500)]
        _, hourly = self.simulate(rows, checks, rv)
        _, six_hour = self.simulate(rows, checks, rv, hours=6, hysteresis=False)
        self.assertEqual(len(hourly), 1)
        self.assertEqual([row["reason"] for row in six_hour], ["initial", "width_expand"])
        self.assertEqual(six_hour[-1]["signal_time"], t + 6 * HOUR)

    def test_exit_in_due_block_supersedes_pending_width_change(self):
        t = self.t
        rv = Forecast(t, np.array([0.020] * 12 + [0.040]))
        checks = [(309, -1, t + HOUR, "check", t + HOUR)]
        rows = [swap(10, t + 12, 2500), swap(309, t + HOUR, 2500),
                swap(310, t + HOUR + 12, 2570), swap(311, t + HOUR + 24, 2560)]
        metrics, moves = self.simulate(rows, checks, rv)
        self.assertEqual([row["status"] for row in moves], ["executed", "superseded_by_exit", "executed"])
        self.assertEqual(moves[-1]["reason"], "exit_up")
        self.assertEqual(moves[-1]["execution_block"], 311)
        self.assertEqual(metrics["resets"], 1)

    def test_future_swaps_do_not_change_real_forecasts_or_signals(self):
        t = self.t
        first = swap(10, t + 12, 2500)
        history = [swap(1 + i, t - DAY - HOUR + i * STEP + 12, 2450 + 100 * (i % 2)) for i in range(297)]
        rows = [first, swap(309, t + HOUR, 3400), swap(310, t + HOUR + 12, 2830)]
        future = [swap(334, t + HOUR + STEP, 3500), swap(335, t + HOUR + STEP + 12, 3600)]
        checks = [(309, -1, t + HOUR, "check", t + HOUR)]
        prefix = []
        for sample in (rows, rows + future):
            closes = list(candle_closes(history + sample, t - DAY - HOUR, t + 2 * HOUR, first[4]))
            forecast = realized(log_returns(closes, t - DAY - HOUR))
            _, moves = self.simulate(sample, checks, forecast)
            prefix.append([row for row in moves if row["signal_time"] <= t + HOUR])
        self.assertEqual(len(prefix[0]), 2)
        self.assertEqual(prefix[0], prefix[1])

    def test_rounding_is_outward(self):
        p, w = 2500, 0.03
        a, b = range_levels(p, w)
        self.assertEqual(a[0] % 10, 0)
        self.assertEqual(b[0] % 10, 0)
        self.assertLessEqual(a[2], p * math.exp(-w))
        self.assertGreaterEqual(b[2], p * math.exp(w))
        self.assertLess(math.log(b[2] / a[2]) / 2 - w, 10 * math.log1p(0.0001))


if __name__ == "__main__":
    unittest.main()
