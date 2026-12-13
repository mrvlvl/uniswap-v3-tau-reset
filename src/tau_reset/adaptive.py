"""Single-position Tau-Reset with a forecast-driven log half-width."""

from dataclasses import dataclass
import math

from .replay import SPACING, price, sqrt_at_tick
from .simulate import Portfolio
from .strategy import unit_liquidity
from .volatility import Forecast

MIN_WIDTH = math.log1p(0.01)
MAX_WIDTH = math.log1p(0.25)
HOUR = 3600


def range_levels(center, half_width):
    # Native tick increases as USDC per WETH decreases.
    log_tick_step = SPACING * math.log1p(0.0001)
    native_center = math.log(1e12 / center)
    lower = math.floor((native_center - half_width) / log_tick_step) * SPACING
    upper = math.ceil((native_center + half_width) / log_tick_step) * SPACING
    return tuple((tick, sqrt, price(sqrt)) for tick in (upper, lower) for sqrt in (sqrt_at_tick(tick),))


def side_of(market, lower_tick, upper_tick):
    return int(market.tick < lower_tick) - int(market.tick >= upper_tick)


def half_width(levels):
    return math.log(levels[-1][2] / levels[0][2]) / 2


@dataclass(frozen=True)
class WidthRule:
    kind: str
    parameter: float
    forecast: Forecast | None = None
    check_hours: int = 0
    hysteresis: bool = False


class AdaptivePortfolio(Portfolio):
    def __init__(self, name, rule, settings, start, trace=None, detailed=True, journal=None):
        super().__init__(name, rule, settings, start, trace, detailed)
        self.pending = None
        self.journal = journal
        self.move_counts = {"exit_up": 0, "exit_down": 0, "width_expand": 0, "width_shrink": 0}

    def target(self, timestamp):
        if self.rule.forecast is None:
            return None, None, self.rule.parameter
        close, sigma = self.rule.forecast.at(timestamp)
        width = min(MAX_WIDTH, max(MIN_WIDTH, self.rule.parameter * sigma))
        return close, sigma, width

    def range_side(self, market):
        return side_of(market, *self.position.ticks)

    def range_snapshot(self, prefix):
        position = self.position
        if position is None:
            return {}
        lower, upper = price(position.edges[-1]), price(position.edges[0])
        return {f"{prefix}_center": self.center, f"{prefix}_lower": lower, f"{prefix}_upper": upper,
                f"{prefix}_half_width": math.log(upper / lower) / 2,
                f"{prefix}_native_tick_lower": position.ticks[0],
                f"{prefix}_native_tick_upper": position.ticks[-1]}

    def instruction(self, reason, market, block, timestamp, forecast_time, log_index=None):
        close, sigma, width = self.target(forecast_time)
        return dict(reason=reason, signal_block=block, signal_time=timestamp, signal_log_index=log_index,
                    signal_price=market.p, forecast_close=close, sigma_6h=sigma, target_half_width=width,
                    **self.range_snapshot("old"))

    def schedule(self, instruction):
        self.pending = instruction
        self.signal = instruction["signal_block"]
        self.due = self.signal + self.settings.lag
        self.signals += 1

    def record(self, instruction, status, market, block=None, timestamp=None, costs=None):
        if self.journal is not None:
            self.journal.append(dict(strategy=self.name, **instruction, status=status,
                                     execution_block=block, execution_time=timestamp,
                                     execution_price=market.p if block is not None else None,
                                     costs_usdc=costs,
                                     **(self.range_snapshot("new") if status == "executed" else {})))

    def on_price(self, market, block, log_index, timestamp, index):
        previous_side = self.side
        self.side = self.range_side(market)
        if self.halted or not self.exit_ready(market, timestamp, previous_side):
            return
        if self.pending is not None:
            # At the due block the old position still earns fees and can exit.
            # An exit then invalidates an already queued same-center update.
            if not self.pending["reason"].startswith("width_"):
                return
            self.record(self.pending, "superseded_by_exit", market)
        reason = "exit_up" if self.side > 0 else "exit_down"
        self.schedule(self.instruction(reason, market, block, timestamp, timestamp, log_index))

    def exit_ready(self, market, timestamp, previous_side):
        return bool(self.side)

    def on_check(self, market, block, timestamp, completed):
        if (not self.rule.check_hours or completed % (self.rule.check_hours * HOUR)
                or self.pending is not None or self.halted or self.side):
            return
        _, _, target = self.target(completed)
        old_width = math.log(price(self.position.edges[0]) / price(self.position.edges[-1])) / 2
        if self.rule.hysteresis and 0.80 * old_width <= target <= 1.25 * old_width:
            return
        levels = range_levels(self.center, target)
        proposed_ticks = [levels[1][0], levels[0][0]]
        if proposed_ticks == self.position.ticks or side_of(market, *proposed_ticks):
            return
        reason = "width_expand" if half_width(levels) > old_width else "width_shrink"
        self.schedule(self.instruction(reason, market, block, timestamp, completed))

    def allocation(self, market, timestamp, initial):
        center = self.center if self.pending["reason"].startswith("width_") else market.p
        levels = range_levels(center, self.pending["target_half_width"])
        return center, levels, unit_liquidity(levels, market.p)

    def execute(self, market, block, timestamp, gas_gwei, initial=False):
        if initial:
            self.pending = self.instruction("initial", market, block, timestamp, timestamp)
        order = self.pending
        if order["reason"].startswith("width_"):
            levels = range_levels(self.center, order["target_half_width"])
            if side_of(market, levels[1][0], levels[0][0]):
                self.record(order, "price_outside_at_execution", market, block, timestamp, 0.0)
                self.pending = self.signal = self.due = None
                return
        old_costs = self.gas + self.swap_fees + self.slippage
        super().execute(market, block, timestamp, gas_gwei, initial)
        self.pending = None
        status = "budget_exhausted" if self.halted else "executed"
        self.record(order, status, market, block, timestamp,
                    self.gas + self.swap_fees + self.slippage - old_costs)
        if not initial and not self.halted:
            self.move_counts[order["reason"]] += 1

    def metrics(self, market, end, terminal_gas):
        if self.pending is not None:
            self.record(self.pending, "window_ended", market)
        return {**super().metrics(market, end, terminal_gas), "move_counts": self.move_counts}

    def rule_description(self):
        return {"kind": self.rule.kind, "parameter": self.rule.parameter,
                "check_hours": self.rule.check_hours, "hysteresis": self.rule.hysteresis}


@dataclass(frozen=True)
class BufferedWidthRule(WidthRule):
    buffer: int = 0


class BufferedWidthPortfolio(AdaptivePortfolio):
    def exit_ready(self, market, timestamp, previous_side):
        if self.side >= 0:
            if self.rule.kind == "down_timer":
                self.returns += int(self.side == 0 and self.since is not None and self.pending is None)
            self.since = None
            return bool(self.side)
        if self.rule.kind == "price_buffer":
            lower = price(self.position.edges[-1])
            return self.rule.buffer == 0 or market.p < lower - self.settings.width * self.rule.buffer
        if previous_side != -1 or self.since is None:
            self.since = timestamp
        return timestamp - self.since >= 60 * self.rule.buffer

    def rule_description(self):
        return {**super().rule_description(), "buffer": self.rule.buffer}
