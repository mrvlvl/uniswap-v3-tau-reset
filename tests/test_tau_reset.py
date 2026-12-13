import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fractal.core.base import Observation
from fractal.core.entities.protocols.uniswap_v3_lp import UniswapV3LPGlobalState
from fractal.strategies.tau_reset_strategy import TauResetParams
from tau_reset.chain import utc
from tau_reset.replay import Q96, amount_deltas, ceil_div, price, sqrt_at_tick
from tau_reset.simulate import Headers, Market, SingleRangePortfolio, run
from tau_reset.strategy import (
    Ladder, LowerBufferTauResetStrategy, Rule, Settings, boundary, finance, price_index, unit_positions,
)


def sqrt_for(price_usdc):
    return int(Q96 * 1_000_000 / price_usdc**0.5)


class TimerTests(unittest.TestCase):
    def test_return_and_side_switch_reset_the_clock(self):
        rule = Rule("timer", 15)
        def step(index, seconds, side=0, since=None):
            return rule.instruction(250, index, 5, seconds, side, since)

        self.assertEqual(step(244, 0), (False, -1, 0))
        self.assertEqual(step(245, 480, -1, 0), (False, 0, None))
        self.assertEqual(step(244, 1200), (False, -1, 1200))
        self.assertEqual(step(244, 1200, -1, 1200), (False, -1, 1200))
        self.assertEqual(step(244, 2160, -1, 1200), (True, -1, 1200))
        self.assertEqual(step(256, 1800, -1, 1200), (False, 1, 1800))
        self.assertEqual(step(256, 2160, 1, 1800), (False, 1, 1800))
        self.assertEqual(Rule("down_timer", 15).instruction(250, 256, 5, 1800, -1, 1200),
                         (True, 1, 1800))

    def test_zero_timer_and_exact_rounded_boundaries(self):
        settings = Settings()
        for index in (244, 245, 255, 256):
            for side, since in ((-1, 6), (0, None), (1, 7)):
                self.assertEqual(Rule("timer").instruction(250, index, 5, 50, side, since),
                                 Rule("immediate").instruction(250, index, 5, 50, side, since))
        low = boundary(245, settings.width)[1]
        high = boundary(256, settings.width)[1]
        self.assertEqual(price_index(low, settings.width), 244)
        self.assertEqual(price_index(low - 1, settings.width), 245)
        self.assertEqual(price_index(high, settings.width), 255)
        self.assertEqual(price_index(high - 1, settings.width), 256)


class PositionTests(unittest.TestCase):
    def test_single_dollar_range_keeps_outer_bounds_and_charges_one_mint(self):
        settings = Settings(tau=5)
        opening = sqrt_for(2504)
        market = Market({"sqrt_price": opening, "reserves": [1, 1], "supply": 1})
        center = price_index(opening, settings.width)
        old_levels, _ = unit_positions(center, settings, market.p)
        portfolio = SingleRangePortfolio("linear", Rule("price_buffer", 35), settings, 12)
        portfolio.execute(market, 10, 12, settings.gas_gwei, initial=True)
        self.assertEqual(portfolio.center, center)
        self.assertEqual(portfolio.position.edges, [old_levels[-1][1], old_levels[0][1]])
        self.assertEqual(len(portfolio.position.entities), 1)
        gas_units = settings.mint_gas + (settings.swap_gas if portfolio.traded else 0)
        self.assertAlmostEqual(portfolio.gas, gas_units * market.p * settings.gas_gwei * 1e-9)

    def test_fixed_liquidity_and_self_financing(self):
        settings = Settings(gas_gwei=0, swap_fee=0, slippage_bps=0)
        opening = sqrt_for(2504)
        execution = sqrt_for(2704)
        levels, units = unit_positions(price_index(opening, settings.width), settings, price(opening))
        lp = Ladder(price(opening), levels, units, settings.capital)
        entry = lp.reconcile(opening, price(opening))
        self.assertAlmostEqual(entry[0] * price(opening) + entry[1], settings.capital, places=7)
        liquidity = lp.liquidity.copy()
        amounts = lp.reconcile(execution, price(execution))
        self.assertEqual(lp.liquidity, liquidity)
        self.assertEqual(lp.reconcile(execution, price(execution), burn=True), amounts)
        costs = finance(*amounts, price(execution), 0.5, 0, 0, settings)
        self.assertAlmostEqual(costs.capital, amounts[0] * price(execution) + amounts[1], places=7)
        self.assertEqual(costs.gas + costs.fee + costs.slippage, 0.0)

    def test_mint_near_tick_boundary(self):
        settings = Settings()
        opening = sqrt_for(2349.635079621057)
        p = price(opening)
        levels, units = unit_positions(price_index(opening, settings.width), settings, p)
        lp = Ladder(p, levels, units, settings.capital)
        x, y = lp.reconcile(opening, p)
        self.assertAlmostEqual(x * p + y, settings.capital, places=7)

    def test_fee_is_split_across_adjacent_intervals_and_zero_outside(self):
        settings = Settings()
        opening = sqrt_for(2504)
        levels, units = unit_positions(price_index(opening, settings.width), settings, price(opening))
        lp = Ladder(price(opening), levels, units, settings.capital)
        a, b, c = lp.edges[4:7]
        liquidity = 10**17
        lp0 = lp.native[4] / (liquidity + lp.native[4])
        lp1 = lp.native[5] / (liquidity + lp.native[5])
        expected = 100 * ((b - a) * lp0 + (c - b) * lp1) / (c - a)
        fee = lp.fee(1, [[a, c, liquidity, 100 * 10**18, 0]])
        self.assertAlmostEqual(expected, fee, places=12)
        self.assertEqual(lp.fee(1, [[lp.edges[-1], lp.edges[-1] + 20, liquidity, 10**18, 0]]), 0)
        # Exact boundary dust follows the contract's tick, which can be either adjacent tick.
        self.assertAlmostEqual(lp.fee(1, [[b, b, liquidity, 10**18, lp.ticks[5] - 1]]), lp0)
        self.assertAlmostEqual(lp.fee(1, [[b, b, liquidity, 10**18, lp.ticks[5]]]), lp1)

    def test_contract_tick_and_amount_rounding(self):
        self.assertEqual(sqrt_at_tick(0), Q96)
        self.assertEqual(sqrt_at_tick(-887272), 4295128739)
        self.assertEqual(sqrt_at_tick(887272), 1461446703485210103287273052203988822378723970342)
        self.assertEqual(amount_deltas(Q96, 2 * Q96, 5, False), (5, 2))
        self.assertEqual(amount_deltas(2 * Q96, Q96, 5, True), (3, 5))
        self.assertEqual(ceil_div(1 * 500, 999500), 1)


class LowerBufferTests(unittest.TestCase):
    def test_lower_buffer_preserves_the_funded_range_and_its_upper_trigger(self):
        strategy = LowerBufferTauResetStrategy(
            TauResetParams(TAU=5, INITIAL_BALANCE=1_000_000),
            bucket_width=10, lower_buffer=35, token0_decimals=6, token1_decimals=18, tick_spacing=10,
        )
        entity = strategy.get_entity("UNISWAP_V3")
        clock = datetime(2024, 9, 1, tzinfo=timezone.utc)

        def step(p):
            strategy.step(Observation(clock, {"UNISWAP_V3": UniswapV3LPGlobalState(
                price=p, fees=20, liquidity=10**17,
            )}))
            position = entity.internal_state
            return position.price_init, position.price_lower, position.price_upper

        step(2512)  # Deposit.
        self.assertEqual(step(2512), (2512, 2460, 2570))
        prev_cash = entity.internal_state.cash
        self.assertEqual(step(2500), (2512, 2460, 2570))
        self.assertGreater(entity.internal_state.cash, prev_cash)
        prev_cash = entity.internal_state.cash
        self.assertEqual(step(2460), (2512, 2460, 2570))
        self.assertEqual(step(2300), (2512, 2460, 2570))
        value_at_2300 = entity.balance
        self.assertEqual(step(2110.01), (2512, 2460, 2570))
        self.assertLess(entity.balance, value_at_2300)
        self.assertEqual(entity.internal_state.cash, prev_cash)
        self.assertEqual(step(2110), (2110, 2050, 2160))
        self.assertEqual(step(2160), (2110, 2050, 2160))
        self.assertEqual(step(2160.01), (2160.01, 2110, 2220))


class Trace(list):
    writerow = list.append


class TimelineTests(unittest.TestCase):
    def test_block_latency_and_prefix_causality(self):
        start, end = "2026-02-10", "2026-02-11"
        t = utc(start)
        entry, exit_, return_ = sqrt_for(2504), sqrt_for(2704), sqrt_for(2505)
        rows = [[100, 1, t + 12, "swap", entry, 0, 0, []],
                [102, 3, t + 36, "swap", exit_, 0, 0, []],
                [102, 4, t + 36, "swap", return_, 0, 0, []],
                [104, 0, t + 60, "swap", return_, 0, 0, []]]
        verified = {"initial": {"block": 90, "sqrt_price": entry, "reserves": [10**9, 10**18], "supply": 10**12},
                    "limits": {end: {"previous": {"block": 105, "timestamp": t + 72}}}}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            traces = []
            for history in (rows, rows + [[105, 0, t + 72, "swap", exit_, 0, 0, []]]):
                with gzip.open(directory / "events.jsonl.gz", "wt") as stream:
                    for row in history:
                        stream.write(json.dumps(row) + "\n")
                trace = Trace()
                variants = [("immediate", Rule("immediate"), Settings())]
                run(directory, verified, variants, start, end, Headers(directory / "headers.json", None),
                    {"immediate": trace})
                traces.append(trace)
        self.assertEqual(traces[0], traces[1][:len(traces[0])])
        executions = [row for row in traces[0] if row[3] == "execute"]
        self.assertEqual(len(executions), 1)
        self.assertEqual((executions[0][0], executions[0][2], executions[0][4]), (103, t + 48, price(return_)))


if __name__ == "__main__":
    unittest.main()
