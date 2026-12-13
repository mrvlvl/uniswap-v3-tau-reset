"""Tau-Reset positions, rules, and self-financing Fractal execution."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import math

from fractal.core.base.entity import Action
from fractal.core.entities.protocols.uniswap_v3_lp import (
    UniswapV3LPConfig, UniswapV3LPEntity, UniswapV3LPGlobalState,
)
from fractal.strategies.tau_reset_strategy import TauResetStrategy

from .replay import SPACING, input_span, price, sqrt_at_tick


@dataclass(frozen=True)
class Settings:
    capital: float = 1_000_000.0
    tau: int = 5
    width: int = 10
    lag: int = 1
    gas_gwei: float | None = 20.0
    mint_gas: int = 430_000
    burn_gas: int = 215_000
    swap_gas: int = 120_000
    v2_gas: int = 200_000
    swap_fee: float = 0.0005
    slippage_bps: float = 2.0
    regime_threshold: float = 0.6

    @property
    def slippage(self):
        return self.slippage_bps / 10_000


@dataclass(frozen=True)
class Rule:
    kind: str
    parameter: int = 0

    def instruction(self, center, index, tau, timestamp, side, since):
        current = int(index > center + tau) - int(index < center - tau)
        if not current:
            return False, 0, None
        if current != side:
            since = timestamp
        if self.kind in ("immediate", "timer", "down_timer"):
            delay = 0 if self.kind == "immediate" or self.kind == "down_timer" and current > 0 else self.parameter
            return timestamp - since >= 60 * delay, current, since
        if self.kind in ("price_buffer", "symmetric_buffer"):
            lower = center - tau - self.parameter
            upper = center + tau + (self.parameter if self.kind == "symmetric_buffer" else 0)
            return index < lower or index > upper, current, since
        return False, current, since


class LowerBufferTauResetStrategy(TauResetStrategy):
    """Fractal's single LP position on the paper's dollar grid with a lower reset threshold."""

    def __init__(self, params, *, bucket_width, lower_buffer, **kwargs):
        if (bucket_width <= 0 or lower_buffer < 0 or int(lower_buffer) != lower_buffer or
                params.TAU < 0 or int(params.TAU) != params.TAU):
            raise ValueError("Tau and lower buffer must be non-negative bucket counts and width must be positive")
        self.bucket_width = bucket_width
        self.lower_buffer = lower_buffer
        super().__init__(params, **kwargs)

    def predict(self):
        entity = self.get_entity("UNISWAP_V3")
        if entity.is_position:
            price = entity.global_state.price
            lower = entity.internal_state.price_lower
            # Buckets are (lower, upper]; the lower trigger belongs to the next bucket down.
            if price <= lower - self.lower_buffer * self.bucket_width:
                return self._rebalance()
            if price <= lower:
                return []
        return super().predict()

    def _rebalance(self):
        actions = super()._rebalance()
        # Keep Fractal's close/open actions and deferred sizing, changing only the mint bounds.
        open_action = actions[-1]
        price = self.get_entity(open_action.entity_name).global_state.price
        center = math.ceil(price / self.bucket_width) - 1
        tau = int(self._params.TAU)
        open_action.action.args.update(
            price_lower=(center - tau) * self.bucket_width,
            price_upper=(center + tau + 1) * self.bucket_width,
        )
        return actions


@lru_cache(maxsize=16384)
def boundary(j, width):
    if j <= 0:
        raise ValueError("Non-positive range boundary on the price grid")
    unrounded = math.log(10**12 / (j * width)) / math.log1p(0.0001) / SPACING
    tick = math.ceil(unrounded - 0.5) * SPACING
    sqrt = sqrt_at_tick(tick)
    return tick, sqrt, price(sqrt)


@lru_cache(maxsize=32768)
def price_index(sqrt, width):
    j = max(1, int(price(sqrt) / width))
    # Price goes down as the native sqrt rises. The upper price boundary belongs to j.
    while sqrt >= boundary(j, width)[1]:
        j -= 1
    while sqrt < boundary(j + 1, width)[1]:
        j += 1
    return j


@lru_cache(maxsize=32768)
def unit_positions(center, settings, p):
    levels = tuple(boundary(j, settings.width) for j in
                   range(center - settings.tau, center + settings.tau + 2))
    return levels, unit_liquidity(levels, p)


def unit_liquidity(levels, p):
    if any(low[1] <= high[1] for low, high in zip(levels, levels[1:])):
        raise ValueError("Rounded range boundaries are not strictly monotone")
    positions = []
    count = len(levels) - 1
    for low, high in zip(levels, levels[1:]):
        a, b = low[2], high[2]
        # Match Fractal's mint arithmetic: near a boundary, a one-ULP
        # root difference can dominate the smaller token leg.
        z = min(max(p, a), b)**0.5
        x = 1 / z - 1 / b**0.5
        y = z - a**0.5
        liquidity = 1 / (count * (p * x + y))
        positions.append((a, b, x * liquidity, y * liquidity, liquidity))
    return positions


@dataclass(frozen=True)
class Costs:
    capital: float
    gas: float
    traded: float
    fee: float
    slippage: float


def finance(weth, usdc, price_usdc, target_weth_share, gas_units, gas_gwei, settings):
    """Solve the two signed linear branches of the capital equation."""
    old_weth = weth * price_usdc
    value = old_weth + usdc
    gas_unit_value = price_usdc * gas_gwei * 1e-9
    gas = gas_units * gas_unit_value
    available = value - gas
    if available <= 0:
        return None
    if abs(target_weth_share * available - old_weth) <= 1e-8:
        return Costs(available, gas, 0.0, 0.0, 0.0)
    gas += settings.swap_gas * gas_unit_value
    available = value - gas
    if available <= 0:
        return None
    direction = 1 if target_weth_share * available > old_weth else -1
    rate = settings.swap_fee + settings.slippage
    capital = (available + direction * rate * old_weth) / (1 + direction * rate * target_weth_share)
    if capital <= 0:
        return None
    traded = abs(target_weth_share * capital - old_weth)
    fee, slippage = traded * settings.swap_fee, traded * settings.slippage
    if not math.isclose(capital + gas + fee + slippage, value, abs_tol=1e-8):
        raise ArithmeticError("Execution violates self-financing")
    return Costs(capital, gas, traded, fee, slippage)


class TokenPairLP(UniswapV3LPEntity):
    """Fractal fixed-liquidity mint/burn primitives with token-pair settlement."""

    def action_mint_pair(self, usdc, weth, lower, upper):
        leftovers = self._open_from_pair(usdc, weth, lower, upper)
        if abs(leftovers[0]) > 1e-6 or abs(leftovers[1]) > 1e-9:
            raise ArithmeticError(
                f"Unexpected Fractal mint leftovers {leftovers} at price {self.global_state.price}"
                f" with bounds {lower}, {upper}"
            )

    def action_burn_pair(self):
        self.burned = self._close_to_pair()


class Ladder:
    def __init__(self, p, levels, positions, capital):
        self.entities = []
        self.edges = [level[1] for level in reversed(levels)]
        self.ticks = [level[0] for level in reversed(levels)]
        self.roots = [math.sqrt(level[2]) for level in levels]
        state = self.state(p)
        xs, ys, ls = [], [], []
        for a, b, x, y, expected in positions:
            entity = TokenPairLP(UniswapV3LPConfig(fee_model="fee_growth", token0_decimals=6, token1_decimals=18))
            entity.update_state(state)
            entity.execute(Action("mint_pair", {"usdc": y * capital, "weth": x * capital, "lower": a, "upper": b}))
            position_liquidity = entity.internal_state.liquidity
            if not math.isclose(position_liquidity, expected * capital, rel_tol=1e-10):
                raise ArithmeticError("Fractal liquidity differs from the independent formula")
            self.entities.append(entity)
            ls.append(position_liquidity)
            root_a, root_b = math.sqrt(a), math.sqrt(b)
            xs.append(position_liquidity * (1 / root_a - 1 / root_b))
            ys.append(position_liquidity * (root_b - root_a))
        self.native = [liquidity * 10**12 for liquidity in reversed(ls)]
        self.liquidity = ls
        self.x_after = [0.0] * (len(xs) + 1)
        self.y_before = [0.0] * (len(xs) + 1)
        for i, amount in enumerate(ys):
            self.y_before[i + 1] = self.y_before[i] + amount
        for i in reversed(range(len(xs))):
            self.x_after[i] = self.x_after[i + 1] + xs[i]

    @staticmethod
    def state(p):
        return UniswapV3LPGlobalState(price=p, fee_growth0=0.0, fee_growth1=0.0)

    def amounts(self, sqrt, p):
        # The ladder is disjoint. At most one interval needs an in-range mark.
        native_index = bisect_right(self.edges, sqrt) - 1
        i = len(self.liquidity) - 1 - native_index
        if i < 0:
            return self.x_after[0], 0.0
        if i >= len(self.liquidity):
            return 0.0, self.y_before[-1]
        z = min(max(math.sqrt(p), self.roots[i]), self.roots[i + 1])
        x = self.x_after[i + 1] + self.liquidity[i] * (1 / z - 1 / self.roots[i + 1])
        y = self.y_before[i] + self.liquidity[i] * (z - self.roots[i])
        return x, y

    def reconcile(self, sqrt, p, burn=False):
        state = self.state(p)
        x = y = 0.0
        for entity, expected in zip(self.entities, self.liquidity, strict=True):
            entity.update_state(state)
            if entity.internal_state.liquidity != expected or entity.internal_state.cash != 0:
                raise ArithmeticError("Fractal changed liquidity or charged duplicate fees within an epoch")
            if burn:
                entity.execute(Action("burn_pair", {}))
                usdc, weth = entity.burned
            else:
                usdc, weth = entity.stable_amount, entity.volatile_amount
            x += weth
            y += usdc
        mark_x, mark_y = self.amounts(sqrt, p)
        if not math.isclose(x, mark_x, abs_tol=1e-8) or not math.isclose(y, mark_y, abs_tol=1e-6):
            raise ArithmeticError("Fractal inventories differ from the independent event mark")
        return x, y

    def fee(self, token, parts, shares=None):
        net = 0.0
        edges = self.edges
        end_index = len(self.native)
        for start, end, hist_liquidity, fee, tick in parts:
            if not hist_liquidity:
                continue
            if start == end:
                index = bisect_right(self.ticks, tick) - 1
                if 0 <= index < end_index:
                    native = self.native[index]
                    share = native / (hist_liquidity + native)
                    net += fee * share
                    if shares is not None:
                        shares.observe(share)
                continue
            low, high = sorted((start, end))
            if low >= edges[-1] or high <= edges[0]:
                continue
            first = max(0, bisect_right(edges, low) - 1)
            denominator = input_span(start, end, token == 0)
            for i in range(first, end_index):
                edge = edges[i]
                if edge >= high:
                    break
                a, b = max(low, edge), min(high, edges[i + 1])
                fraction = input_span(a, b, token == 0) / denominator
                native = self.native[i]
                share = native / (hist_liquidity + native)
                net += fee * fraction * share
                if shares is not None:
                    shares.observe(share)
        return net / (1e6 if token == 0 else 1e18)
