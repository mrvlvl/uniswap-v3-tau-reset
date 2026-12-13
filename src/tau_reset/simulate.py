"""Chronological execution, benchmarks, calibration and performance attribution."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import asdict, replace
from datetime import datetime
import gzip
from hashlib import sha256
from heapq import merge
from importlib.metadata import version
from io import TextIOWrapper
from itertools import chain, groupby
import json
import math
import os
from pathlib import Path
import statistics

from .chain import DEFAULT_RPC, END, START, TEST, UTC, WARMUP, Rpc, read_json, store_json, utc
from .replay import assert_digest, price
from .strategy import Ladder, Rule, Settings, boundary, finance, price_index, unit_liquidity, unit_positions

DAY = 86400
DURATIONS = (0, 5, 15, 30, 60, 120, 240, 480, 1440)
BUFFERS = (0, 5, 10, 15, 20, 25, 30, 35, 40)
GRIDS = {"timer": DURATIONS, "price_buffer": BUFFERS, "down_timer": DURATIONS, "symmetric_buffer": BUFFERS}
SHARE_LIMITS = (0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0)
TRACE_HEADER = (
    "block", "log_index", "timestamp", "event", "price", "capital", "center", "side",
    "timer_start", "signal_block", "due_block", "asset_weth", "asset_usdc",
    "wallet_weth", "wallet_usdc", "accrued_weth", "accrued_usdc", "lp_fee_usdc_at_swap",
    "total_lp_fees", "gas", "swap_fees", "slippage", "traded", "inventory_pnl",
)


class Headers:
    """Archive cache for executable blocks without a pool log and historical gas."""

    def __init__(self, path, rpc):
        self.path = path
        self.rpc = rpc
        self.rows = read_json(path) if path.exists() else {}
        self.dirty = False
        self.used = {}

    def fetch(self, block, gas=False, known_time=None):
        key = str(block)
        row = self.rows.get(key)
        needed = "gas_gwei" if gas else "timestamp"
        if row is None or needed not in row:
            if self.rpc is None:
                raise RuntimeError(f"Missing archived {needed} for block {block}; rerun with --online")
            if row is None:
                row = self.rpc.header(block)
            if gas:
                history = self.rpc.get("eth_feeHistory", "0x1", hex(block), [50])
                if (int(history["oldestBlock"], 16) != block or
                        int(history["baseFeePerGas"][0], 16) != row["base_fee"] or
                        len(history["reward"]) != 1):
                    raise ValueError(f"Gas history disagrees with header at block {block}")
                row["gas_gwei"] = (row["base_fee"] + int(history["reward"][0][0], 16)) / 1e9
            self.rows[key] = row
            self.dirty = True
        if known_time is not None and row["timestamp"] != known_time:
            raise ValueError(f"RPC block timestamp disagrees with logs at {block}")
        self.used[key] = {k: v for k, v in row.items() if k != "gas_gwei" or gas}
        return row

    def preload_gas(self, blocks):
        missing = [block for block in sorted(set(blocks)) if "gas_gwei" not in self.rows.get(str(block), {})]
        if missing and self.rpc is not None:
            print(f"Downloading gas prices for {len(missing):,} execution blocks", flush=True)
            with ThreadPoolExecutor(max_workers=8) as pool:
                for index, _ in enumerate(pool.map(lambda block: self.fetch(block, True), missing), 1):
                    if index % 500 == 0:
                        self.save()
                        print(f"Historical gas: {index:,}/{len(missing):,} blocks", flush=True)

    def save(self):
        if self.dirty:
            store_json(self.path, self.rows)
            self.dirty = False


class Market:
    def __init__(self, initial):
        self.sqrt = initial["sqrt_price"]
        self.tick = initial.get("tick")
        self.p = price(self.sqrt)
        self.r0, self.r1 = initial["reserves"]
        self.supply = initial["supply"]

    def swap(self, sqrt, tick=None):
        self.sqrt = sqrt
        self.tick = tick
        self.p = price(sqrt)

    def update_v2(self, values):
        self.r0, self.r1, self.supply = values


class Shares:
    def __init__(self):
        self.sum = self.max = 0.0
        self.counts = [0] * len(SHARE_LIMITS)

    def observe(self, share):
        self.sum += share
        self.max = max(self.max, share)
        for i, limit in enumerate(SHARE_LIMITS):
            if share <= limit:
                self.counts[i] += 1
                break

    def summary(self):
        count = sum(self.counts)
        return {"segments": count, "max": self.max, "mean": self.sum / count if count else None,
                "histogram": dict(zip(SHARE_LIMITS, self.counts, strict=True))}


class Portfolio:
    def __init__(self, name, rule, settings, start, trace=None, detailed=True):
        self.name, self.rule, self.settings, self.trace = name, rule, settings, trace
        self.start = start
        self.entry = None
        self.position = None
        self.center = None
        self.lp_tokens = 0.0
        self.wallet_weth = 0.0
        self.wallet_usdc = settings.capital
        self.fee_weth = self.fee_usdc = 0.0
        self.total_fee_weth = self.total_fee_usdc = self.total_fees = 0.0
        self.gas = self.swap_fees = self.slippage = self.traded = 0.0
        self.inventory_pnl = 0.0
        self.side = 0
        self.since = self.signal = self.due = None
        self.halted = False
        self.execution_blocks = []
        self.resets = self.signals = self.returns = self.switches = 0
        self.outside_time = 0
        self.clock = start
        self.last_mark = self.peak = settings.capital
        self.mdd = 0.0
        self.days = []
        self.shares = Shares() if detailed else None
        self.outside_control_fees = self.outside_own_fees = 0.0
        self.last_fee = 0.0

    def clock_to(self, timestamp):
        if timestamp < self.clock:
            raise ValueError("Execution time went backwards")
        if self.side:
            self.outside_time += timestamp - self.clock
        self.clock = timestamp

    def amounts(self, market):
        x, y = self.wallet_weth + self.fee_weth, self.wallet_usdc + self.fee_usdc
        if self.position is not None:
            lp_x, lp_y = self.position.amounts(market.sqrt, market.p)
            x, y = x + lp_x, y + lp_y
        elif self.lp_tokens:
            share = self.lp_tokens / market.supply
            x, y = x + share * market.r1 / 1e18, y + share * market.r0 / 1e6
        return x, y

    def mark(self, market):
        x, y = self.amounts(market)
        return x * market.p + y

    def observe(self, market, block, log_index, timestamp, event):
        x, y = self.amounts(market)
        equity = x * market.p + y
        if event in ("swap", "v2") and self.entry is not None:
            self.inventory_pnl += equity - self.last_mark - self.last_fee
        self.last_mark = equity
        self.peak = max(self.peak, equity)
        self.mdd = max(self.mdd, 1 - equity / self.peak)
        if self.trace is not None:
            self.trace.writerow((block, log_index, timestamp, event, market.p, round(equity, 7),
                                 self.center, self.side, self.since, self.signal, self.due,
                                 round(x, 12), round(y, 7), self.wallet_weth, self.wallet_usdc,
                                 self.fee_weth, self.fee_usdc, self.last_fee, self.total_fees,
                                 self.gas, self.swap_fees, self.slippage, self.traded, self.inventory_pnl))

    def apply_costs(self, costs):
        self.gas += costs.gas
        self.traded += costs.traded
        self.swap_fees += costs.fee
        self.slippage += costs.slippage

    def execute(self, market, block, timestamp, gas_gwei, initial=False):
        self.clock_to(timestamp)
        self.last_fee = 0.0
        self.execution_blocks.append(block)
        if initial:
            self.entry = timestamp
            self.wallet_usdc = self.settings.capital / 2
            self.wallet_weth = self.wallet_usdc / market.p
            if self.rule.kind == "hold":
                self.observe(market, block, None, timestamp, "initial")
                return

        self.due, self.signal, self.since, self.side = None, None, None, 0
        x, y = self.amounts(market)
        if self.rule.kind == "v2":
            weth_value = market.p * market.r1 / 1e18
            reserves_value = weth_value + market.r0 / 1e6
            costs = finance(x, y, market.p, weth_value / reserves_value, self.settings.v2_gas,
                            gas_gwei, self.settings)
            if costs is not None:
                self.lp_tokens = costs.capital / reserves_value * market.supply
        else:
            c, levels, positions = self.allocation(market, timestamp, initial)
            target_share = market.p * sum(row[2] for row in positions)
            count = len(positions)
            gas_units = count * (self.settings.mint_gas + (0 if initial else self.settings.burn_gas))
            costs = finance(x, y, market.p, target_share, gas_units, gas_gwei, self.settings)
            if costs is not None:
                if self.position is not None:
                    self.position.reconcile(market.sqrt, market.p, burn=True)
                self.position = Ladder(market.p, levels, positions, costs.capital)
                self.center = c
                self.resets += int(not initial)
        if costs is None:
            self.halted = True
            if self.position is not None:
                self.side = self.range_side(market)
            self.observe(market, block, None, timestamp, "failed")
            return
        self.apply_costs(costs)
        self.wallet_weth = self.wallet_usdc = self.fee_usdc = self.fee_weth = 0.0
        if not math.isclose(self.mark(market), costs.capital, abs_tol=1e-6):
            raise ArithmeticError("Portfolio equity differs from execution budget")
        self.observe(market, block, None, timestamp, "initial" if initial else "execute")

    def allocation(self, market, timestamp, initial):
        c = price_index(market.sqrt, self.settings.width)
        levels, positions = unit_positions(c, self.settings, market.p)
        return c, levels, positions

    def range_side(self, market):
        index = price_index(market.sqrt, self.settings.width)
        return int(index > self.center + self.settings.tau) - int(index < self.center - self.settings.tau)

    def on_swap(self, market, block, log_index, timestamp, token, parts, index):
        self.clock_to(timestamp)
        self.last_fee = 0.0
        if self.entry is not None:
            if self.position is not None:
                amount = self.position.fee(token, parts, self.shares)
                if token == 0:
                    self.fee_usdc += amount
                    self.total_fee_usdc += amount
                    self.last_fee = amount
                else:
                    self.fee_weth += amount
                    self.total_fee_weth += amount
                    self.last_fee = amount * market.p
                self.total_fees += self.last_fee
                self.on_price(market, block, log_index, timestamp, index)
        self.observe(market, block, log_index, timestamp, "swap")

    def on_price(self, market, block, log_index, timestamp, index):
        old_side = self.side
        if self.due is None and not self.halted:
            signal, self.side, self.since = self.rule.instruction(
                self.center, index, self.settings.tau, timestamp, self.side, self.since)
            if signal:
                self.signal = block
                self.due = block + self.settings.lag
                self.signals += 1
            elif self.rule.kind in ("timer", "down_timer") and old_side:
                self.returns += int(self.side == 0)
                self.switches += int(self.side == -old_side)
        else:
            self.side = self.range_side(market)

    def close_day(self, market, boundary, regime):
        self.clock_to(boundary)
        if self.position is not None:
            self.position.reconcile(market.sqrt, market.p)
        equity = self.mark(market)
        previous = self.days[-1][1] if self.days else self.settings.capital
        self.days.append((boundary - DAY, equity, equity / previous - 1, regime, equity - previous,
                          self.total_fees, self.gas, self.swap_fees, self.slippage, self.resets))

    def rule_description(self):
        return asdict(self.rule)

    def metrics(self, market, end, terminal_gas):
        equity = self.mark(market)
        x, y = self.amounts(market)
        duration = (end - self.start) / DAY
        returns = [row[2] for row in self.days]
        deviation = statistics.stdev(returns) if len(returns) > 1 else 0
        regimes = defaultdict(lambda: {"days": 0, "pnl": 0.0})
        for _, _, _, regime, pnl, *_ in self.days:
            regimes[regime]["days"] += 1
            regimes[regime]["pnl"] += pnl
        burn_units = 0
        if self.position is not None:
            burn_units = self.settings.burn_gas * len(self.position.entities)
        elif self.lp_tokens:
            burn_units = self.settings.v2_gas
        liquidation = finance(x, y, market.p, 0, burn_units, terminal_gas, self.settings)
        # Remaining WETH fees are marked at the event price for attribution. Their
        # subsequent price changes enter inventory PnL through the same inventory mark.
        decomposition = self.inventory_pnl + self.total_fees - self.gas - self.swap_fees - self.slippage
        if not math.isclose(equity - self.settings.capital, decomposition, rel_tol=5e-9, abs_tol=0.005):
            raise ArithmeticError(f"PnL attribution fails for {self.name}: {equity - self.settings.capital} != {decomposition}")
        return {
            "rule": self.rule_description(), "settings": asdict(self.settings), "terminal": equity,
            "pnl": equity - self.settings.capital, "return": equity / self.settings.capital - 1,
            "annual_return": (equity / self.settings.capital) ** (365 / duration) - 1,
            "sharpe": math.sqrt(365) * statistics.mean(returns) / deviation if deviation else None,
            "mdd": self.mdd, "weth_share": x * market.p / equity,
            "weth": x, "usdc": y, "weth_fees": self.total_fee_weth, "usdc_fees": self.total_fee_usdc,
            "fees_usdc_at_swaps": self.total_fees, "gas": self.gas, "swap_fees": self.swap_fees,
            "slippage": self.slippage, "traded": self.traded, "turnover": self.traded / self.settings.capital,
            "inventory_pnl": self.inventory_pnl, "resets": self.resets, "signals": self.signals,
            "returns_without_signal": self.returns, "side_switches_without_signal": self.switches,
            "outside_seconds": self.outside_time,
            "outside_fraction": self.outside_time / (end - self.entry) if self.entry is not None else None,
            "waiting_immediate_fees": self.outside_control_fees, "waiting_own_fees": self.outside_own_fees,
            "liquidity_share": self.shares.summary() if self.shares is not None else None,
            "halted": self.halted, "pending_block": self.due, "execution_blocks": self.execution_blocks,
            "liquidated_terminal": liquidation.capital if liquidation is not None else None,
            "regimes": dict(regimes),
        }


class SingleRangePortfolio(Portfolio):
    """Keep the original dollar-grid signals and open one position across the outer bounds."""

    def allocation(self, market, timestamp, initial):
        width, tau = self.settings.width, self.settings.tau
        center = price_index(market.sqrt, width)
        levels = (boundary(center - tau, width), boundary(center + tau + 1, width))
        return center, levels, unit_liquidity(levels, market.p)


def regime(prices, threshold):
    if len(prices) < 8:
        raise ValueError("Eight preceding daily prices required for regime classification")
    changes = [math.log(b / a) for a, b in zip(prices[-8:-1], prices[-7:])]
    total = sum(changes)
    absolute = sum(map(abs, changes))
    if absolute and abs(total) / absolute >= threshold:
        return "up" if total > 0 else "down"
    return "mixed"


def events(path):
    with gzip.open(path, "rt") as source:
        for line in source:
            yield json.loads(line)


def run(processed, verified, variants, start, end, headers, traces=None, detailed=True, warmup=WARMUP,
        *, portfolio_factory=Portfolio, checks=()):
    begin, stop = utc(start), utc(end)
    end_header = verified["limits"][end]["previous"]
    stop_block = end_header["block"] + 1
    market = Market(verified["initial"])
    prior_prices = []
    next_day = utc(warmup) + DAY
    portfolios = [portfolio_factory(name, rule, settings, begin, traces.get(name) if traces else None, detailed)
                  for name, rule, settings in variants]
    timed = [p.on_check for p in portfolios if hasattr(p, "on_check")]
    imm = next((p for p in portfolios if p.name == "immediate"), None)
    v2 = next((p for p in portfolios if p.rule.kind == "v2"), None)
    threshold = variants[0][2].regime_threshold
    initial_needed = True

    def roll_days(timestamp):
        nonlocal next_day
        while timestamp >= next_day:
            if next_day > begin:
                mode = regime(prior_prices, threshold)
                for portfolio in portfolios:
                    portfolio.close_day(market, next_day, mode)
            prior_prices.append(market.p)
            next_day += DAY

    def execute_at(portfolio, block, timestamp, initial=False):
        settings = portfolio.settings
        header = headers.fetch(block, settings.gas_gwei is None, timestamp) if timestamp is None or settings.gas_gwei is None else None
        actual_time = header["timestamp"] if header is not None else timestamp
        gas_gwei = settings.gas_gwei if settings.gas_gwei is not None else header["gas_gwei"]
        roll_days(actual_time)
        portfolio.execute(market, block, actual_time, gas_gwei, initial)

    last_market_block = verified["initial"]["block"]
    last_market_time = None

    def pending_before(block, right_block, right_time):
        valid = [(p.due, p) for p in portfolios if p.due is not None and p.due < block]
        for due, portfolio in sorted(valid, key=lambda pair: pair[0]):
            exact_time = None
            if due == right_block:
                exact_time = right_time
            elif (last_market_time is not None and last_market_block < due < right_block
                  and right_time - last_market_time == 12 * (right_block - last_market_block)):
                # Two archival timestamps prove every intermediate mainnet slot is populated.
                exact_time = last_market_time + 12 * (due - last_market_block)
            execute_at(portfolio, due, exact_time)

    observed_swaps = 0
    records = events(processed / "events.jsonl.gz")
    if checks:
        records = merge(records, checks, key=lambda row: (row[0], row[1]))
    for block, rows in groupby(records, key=lambda row: row[0]):
        if block >= stop_block:
            break
        first = next(rows)
        pending_before(block, block, first[2])
        have_swap = False
        completed_checks = []
        for _, log_index, timestamp, event, *data in chain((first,), rows):
            roll_days(timestamp)
            in_period = timestamp >= begin
            if event == "swap":
                have_swap = True
                market.swap(data[0], data[1])
                if in_period:
                    observed_swaps += 1
                    token, parts = data[2:]
                    index = price_index(market.sqrt, variants[0][2].width)
                    for p in portfolios:
                        was_waiting = bool(p.side and p.due is None)
                        p.on_swap(market, block, log_index, timestamp, token, parts, index)
                        if imm is not None and p.rule.kind in ("timer", "down_timer") and was_waiting:
                            p.outside_control_fees += imm.last_fee
                            p.outside_own_fees += p.last_fee
            elif event == "check":
                completed_checks.append(data[0])
            else:
                market.update_v2(data)
                if v2 is not None and in_period:
                    v2.last_fee = 0.0
                    v2.observe(market, block, log_index, timestamp, "v2")
        last_market_block, last_market_time = block, timestamp
        if timestamp >= begin:
            if not initial_needed:
                for completed in completed_checks:
                    for check in timed:
                        check(market, block, timestamp, completed)
            if initial_needed and have_swap:
                for p in portfolios:
                    execute_at(p, block, timestamp, initial=True)
                initial_needed = False
            for p in portfolios:
                if p.due == block:
                    execute_at(p, block, timestamp)
    pending_before(stop_block, end_header["block"], end_header["timestamp"])
    roll_days(stop)
    if initial_needed or not observed_swaps:
        raise ValueError("Period contains no V3 swaps")
    evaluated = {}
    for p in portfolios:
        if len(p.days) != (stop - begin) // DAY:
            raise ValueError("Daily output does not span the requested UTC window")
        gas = p.settings.gas_gwei
        if gas is None:
            gas = headers.fetch(end_header["block"], True, end_header["timestamp"])["gas_gwei"]
        evaluated[p.name] = p.metrics(market, stop, gas)
    return evaluated, portfolios


def write_daily(out, portfolios):
    with (out / "daily.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("strategy", "day", "capital", "return", "regime", "pnl", "lp_fees",
                         "gas", "swap_fees", "slippage", "resets"))
        for portfolio in portfolios:
            writer.writerows((portfolio.name, datetime.fromtimestamp(row[0], UTC).date().isoformat(),
                              *row[1:]) for row in portfolio.days)


def choose(grid, metrics):
    # Compare at cent precision and apply the smaller-parameter tie break.
    return max(grid, key=lambda param: (round(metrics[param]["terminal"] * 100), -param))


def calibrate(processed, out, verified, headers, settings):
    grouped = {kind: {value: ("immediate" if value == 0 else f"{kind}_{value}") for value in grid}
               for kind, grid in GRIDS.items()}
    variants = [("immediate", Rule("immediate"), settings)]
    variants.extend((name, Rule(kind, value), settings) for kind, names in grouped.items()
                    for value, name in names.items() if value)
    scores, _ = run(processed, verified, variants, START, TEST, headers, detailed=False)
    results = {kind: {value: scores[name] for value, name in group.items()} for kind, group in grouped.items()}
    winners = {kind: choose(grid, results[kind]) for kind, grid in GRIDS.items()}
    store_json(out / "calibration.json", {"start": START, "end_exclusive": TEST,
               "raw_manifest_sha256": verified["raw_manifest_sha256"], "settings": asdict(settings),
               "results": results, "winners": winners})
    return winners


def test_variants(winners, settings):
    return [("immediate", Rule("immediate"), settings),
            *((kind, Rule(kind, winners[kind]), settings) for kind in GRIDS),
            ("hold", Rule("hold"), settings), ("v2", Rule("v2"), settings), ("passive_v3", Rule("passive"), settings)]


def implementation_hashes():
    package = Path(__file__).parent
    return {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(package.glob("*.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "test", "sensitivity"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed/ethereum"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/ethereum"))
    parser.add_argument("--online", action="store_true", help="Download and cache missing execution headers")
    parser.add_argument("--no-traces", action="store_true", help="Skip compressed event-level CSVs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    gas_path = args.processed / "execution_headers.json"
    headers = Headers(gas_path, Rpc(os.environ.get("TAU_ETH_RPC", DEFAULT_RPC)) if args.online else None)
    settings = Settings()
    try:
        if args.stage == "calibrate":
            winners = calibrate(args.processed, args.out, verified, headers, settings)
            print(json.dumps(winners), flush=True)
            return
        frozen = read_json(args.out / "calibration.json")
        if frozen["raw_manifest_sha256"] != verified["raw_manifest_sha256"] or frozen["settings"] != asdict(settings):
            raise ValueError("Calibration was produced with a different dataset or configuration")
        variants = test_variants(frozen["winners"], settings)
        info = {
            "start": TEST, "end_exclusive": END, "raw_manifest_sha256": verified["raw_manifest_sha256"],
            "events_sha256": verified["events_sha256"], "fractal_defi": version("fractal-defi"),
            "calibration_sha256": sha256((args.out / "calibration.json").read_bytes()).hexdigest(),
            "implementation": implementation_hashes(),
        }
        if args.stage == "test":
            with ExitStack() as stack:
                traces = {}
                temporary = {}
                if not args.no_traces:
                    for name, _, _ in variants:
                        path = args.out / f".{name}.csv.gz.partial"
                        raw = stack.enter_context(path.open("wb"))
                        zipped = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                                  compresslevel=2, mtime=0))
                        stream = stack.enter_context(TextIOWrapper(zipped, newline=""))
                        traces[name] = csv.writer(stream)
                        traces[name].writerow(TRACE_HEADER)
                        temporary[name] = path
                metrics, portfolios = run(args.processed, verified, variants, TEST, END, headers, traces)
            for name, path in temporary.items():
                path.replace(args.out / f"{name}.csv.gz")
            write_daily(args.out, portfolios)
            info["metrics"] = metrics
            info["delta_timer_immediate"] = metrics["timer"]["terminal"] - metrics["immediate"]["terminal"]
            info["delta_timer_price_buffer"] = metrics["timer"]["terminal"] - metrics["price_buffer"]["terminal"]
            store_json(args.out / "test.json", info)
            print(json.dumps({name: round(row["terminal"], 2) for name, row in metrics.items()}), flush=True)
        else:
            scenarios = {"lag_2": {"lag": 2}, "gas_swap_80000": {"swap_gas": 80_000},
                         "gas_swap_180000": {"swap_gas": 180_000},
                         "historical_gas": {"gas_gwei": None}, "capital_100000": {"capital": 100_000.0},
                         **{f"slippage_{bps}": {"slippage_bps": float(bps)} for bps in (0, 5, 10)}}
            base = [v for v in variants if v[0] in ("immediate", "timer", "price_buffer")]
            baseline = read_json(args.out / "test.json")
            if baseline["calibration_sha256"] != info["calibration_sha256"]:
                raise ValueError("Sensitivity requires the corresponding completed baseline test")
            gas_blocks = [block for name, _, _ in base for block in baseline["metrics"][name]["execution_blocks"]]
            gas_blocks.append(verified["limits"][END]["previous"]["block"])
            headers.preload_gas(gas_blocks)
            scenarios_variants = [(f"{case}/{name}", rule, replace(setting, **changes))
                                  for case, changes in scenarios.items() for name, rule, setting in base]
            info["metrics"], _ = run(args.processed, verified, scenarios_variants, TEST, END, headers, detailed=True)
            info["historical_headers"] = sorted(int(key) for key, row in headers.used.items() if "gas_gwei" in row)
            used_gas = {key: headers.used[str(key)] for key in info["historical_headers"]}
            info["historical_headers_sha256"] = sha256(json.dumps(used_gas, sort_keys=True).encode()).hexdigest()
            store_json(args.out / "sensitivity.json", info)
            print(json.dumps({key: round(row["terminal"], 2) for key, row in info["metrics"].items()}), flush=True)
    finally:
        headers.save()


if __name__ == "__main__":
    main()
