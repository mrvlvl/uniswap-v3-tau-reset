"""Reproduce the September 2024 Urusov tables and run Fractal's built-in Tau-Reset."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path

import numpy as np

from author_fee_model import MISSING, evaluate, pool_bucket_values, position_weights, profiles
from fractal.core.base import Action, Observation
from fractal.core.entities.protocols.uniswap_v3_lp import UniswapV3LPConfig, UniswapV3LPGlobalState
from fractal.strategies.tau_reset_strategy import TauResetParams, TauResetStrategy
from run_author_2026 import CACHE_FIT, EXPORT, allocations, model_files
from tau_reset.chain import store_json
from tau_reset.replay import SPACING, assert_digest
from tau_reset.strategy import Ladder, LowerBufferTauResetStrategy, TokenPairLP
from verify_paper_baseline import (
    CSV_PRICE_RTOL, END, FEE, INITIAL_WEALTH, INPUT_FILES, SOURCE_COMMIT, START,
    TAU, WIDTH, amounts_per_liquidity, bucket, epoch_starts, september_swaps, sheet_columns,
)


MODES = ("paper", "continuous_mark", "fixed_liquidity")
METRICS = (
    "epochs", "positive_reallocations_pct", "gas", "earned_fees",
    "terminal", "annual_return_pct", "mdd_pct", "sharpe",
)

# USD amounts expanded from thousands. Risk metrics use the printed precision.
TABLE4 = dict(zip((*range(0, 41, 5), "B&H"), (
    (55, 51.9, 18700, 151200, 809800, -92.0, -19.9, -7.7),
    (31, 66.7, 10700, 119700, 868500, -81.6, -17.9, -3.8),
    (21, 75.0, 7200, 95400, 917000, -64.7, -13.9, -2.3),
    (13, 83.3, 4500, 72700, 989400, -12.0, -16.3, -0.2),
    (9, 87.5, 3200, 86600, 1054400, 88.9, -11.8, 1.7),
    (11, 90.0, 3800, 85600, 1009700, 12.2, -13.5, 0.3),
    (11, 90.0, 3800, 65600, 999100, -1.1, -12.6, 0.05),
    (4, 100.0, 1500, 35900, 1093400, 192.1, -12.9, 2.5),
    (4, 100.0, 1500, 35900, 1093400, 192.1, -12.9, 2.5),
    (None, None, None, None, 1035500, 51.9, -16.2, 0.9),
), strict=True))

TABLE3 = {
    0: (6646, None, 143400, 142100, 0, -100.0, -100.0, None),
    1: (641, None, 58900, 341300, 469000, -100.0, -53.3, None),
    2: (241, None, 37400, 254700, 636800, -99.6, -36.5, -13.5),
    5: (55, None, 18700, 151200, 809800, -92.0, -19.9, -7.7),
    10: (16, None, 10500, 81100, 929000, -58.7, -10.9, -3.1),
    20: (4, None, 5300, 35600, 1008400, 10.5, -10.3, 0.4),
    40: (1, None, 2700, 18600, 1090200, 181.9, -9.9, 3.4),
    "B&H": TABLE4["B&H"],
}


def mint(price, x, y, low, high, *, fee_model="fee_growth"):
    entity = TokenPairLP(UniswapV3LPConfig(fee_model=fee_model, token0_decimals=6, token1_decimals=18))
    entity.update_state(Ladder.state(price))
    entity.execute(Action("mint_pair", {"usdc": y, "weth": x, "lower": low, "upper": high}))
    return entity


class FractalMarks:
    """Cache Fractal's unit inventories on the paper's exact $10 grid."""

    def __init__(self, prices):
        self.buckets = bucket(prices)
        first, last = self.buckets.min() - 40, self.buckets.max() + 40
        self.first = first
        self.full_weth, self.full_usdc = np.zeros(last - first + 1), np.zeros(last - first + 1)
        self.inside_weth, self.inside_usdc = np.empty(len(prices)), np.empty(len(prices))
        units = []
        for j in range(first, last + 1):
            low, high = WIDTH * j, WIDTH * (j + 1)
            unit = mint(low, 1 / low**0.5 - 1 / high**0.5, 0, low, high)
            self.full_weth[j - first] = unit.volatile_amount
            unit.update_state(Ladder.state(high))
            self.full_usdc[j - first] = unit.stable_amount
            units.append(unit)
        for i, j in enumerate(self.buckets):
            unit = units[j - first]
            unit.update_state(Ladder.state(prices[i]))
            self.inside_weth[i] = unit.volatile_amount
            self.inside_usdc[i] = unit.stable_amount

    def amounts(self, start, end, bins):
        idx = self.buckets[start:end, None]
        x = np.where(idx < bins, self.full_weth[bins - self.first], 0)
        y = np.where(idx > bins, self.full_usdc[bins - self.first], 0)
        return (
            np.where(idx == bins, self.inside_weth[start:end, None], x),
            np.where(idx == bins, self.inside_usdc[start:end, None], y),
        )


def mint_ladder(price, bins, x, y, values, weight, capital, *, fee_model="fee_growth"):
    liquidity = capital * weight / values
    return [
        mint(price, liq * x0, liq * y0, WIDTH * j, WIDTH * (j + 1), fee_model=fee_model)
        for j, liq, x0, y0 in zip(bins, liquidity, x, y, strict=True)
    ]


def settle_fixed(prices, bins, x, y, values, weight, capital):
    entities = mint_ladder(prices[0], bins, x[0], y[0], values[0], weight, capital)
    liquidity = np.array([entity.internal_state.liquidity for entity in entities])
    ending_state = Ladder.state(prices[-1])
    burned_value = 0.0
    for entity in entities:
        entity.update_state(ending_state)
        entity.execute(Action("burn_pair", {}))
        usdc, weth = entity.burned
        burned_value += usdc + weth * prices[-1]
    np.testing.assert_allclose(values[0] @ liquidity, capital, atol=1e-6, rtol=0)
    np.testing.assert_allclose(values[-1] @ liquidity, burned_value, atol=1e-6, rtol=0)
    return liquidity


def run(prices, marks, starts, weights, tau, means, variances, profile_grid, *, reinvest=True):
    n_bins = 2 * tau + 1
    equity, principal, fees = (np.zeros((len(MODES), len(prices))) for _ in range(3))
    gas = np.zeros(len(prices))
    equity[:, 0] = principal[:, 0] = INITIAL_WEALTH
    end_values = []
    for start, end, weight in zip(starts, np.r_[starts[1:], len(prices) - 1], weights, strict=True):
        if start == end:
            continue
        path = prices[start:end + 1]
        bins = marks.buckets[start] + np.arange(-tau, tau + 1)
        x, y = marks.amounts(start, end + 1, bins)
        values = x * path[:, None] + y
        # All three branches retain the published fee and gas models.
        fee_per_liq = FEE * (path[1:, None] * np.maximum(np.diff(x, axis=0), 0) +
                             np.maximum(np.diff(y, axis=0), 0))
        actual = means[start:end]
        pool_values = pool_bucket_values(
            path[:-1, None], path[1:, None], bins, actual, variances[start:end], profile_grid,
        )
        entry_gas = 430_000 * 20e-9 * n_bins * path[0]
        exit_gas = 215_000 * 20e-9 * n_bins * path[-1]
        gas[start + 1] += entry_gas
        gas[end] += exit_gas
        capital = (equity[:, start] if reinvest else principal[:, start]) - entry_gas
        cash = 0.0 if reinvest else (equity[:, start] - principal[:, start])[:, None]
        fee_allowed = (actual != MISSING) & (actual != -3)
        # The authors resize each bucket to the epoch's weights before each pair.
        coefficient = fee_per_liq / values[:-1]
        factor = (values[1:] / values[:-1]) @ weight
        for step, index in enumerate(range(start + 1, end + 1)):
            if fee_allowed[step]:
                fees[:2, index] = np.minimum(capital[:2, None] * weight, pool_values[step]) @ coefficient[step]
            if actual[step] != MISSING:
                capital[0] *= factor[step]
            capital[1] *= factor[step]
            principal[:2, index] = capital[:2]
        # Fractal mints once per epoch. Every mark is calculated with the minted L.
        held = settle_fixed(path, bins, x, y, values, weight, capital[2])
        principal[2, start + 1:end + 1] = values[1:] @ held
        pool_liquidity = pool_values / values[:-1]
        earned = np.sum(np.minimum(held, pool_liquidity) * fee_per_liq, axis=1)
        fees[2, start + 1:end + 1] = np.where(fee_allowed, earned, 0)
        principal[:, end] -= exit_gas
        sl = slice(start + 1, end + 1)
        equity[:, sl] = principal[:, sl] + cash + fees[:, sl].cumsum(axis=1)
        end_values.append(equity[:, end])
    return equity, principal, fees, gas, np.asarray(end_values)


def drawdown(equity):
    return 100 * float((equity / np.maximum.accumulate(equity) - 1).min())


def annual_return(value):
    return 100 * ((value / INITIAL_WEALTH)**12 - 1)


def path_metrics(equity, day_ends):
    terminal = float(equity[-1])
    daily = np.diff(np.r_[equity[0], equity[day_ends]]) / np.r_[equity[0], equity[day_ends[:-1]]]
    return_pct = 100 * (terminal / INITIAL_WEALTH - 1)
    return {
        "terminal": terminal,
        "period_return_pct": return_pct,
        "annual_return_pct": annual_return(terminal),
        "mdd_pct": drawdown(equity),
        "sharpe": float(np.sqrt(365) * daily.mean() / daily.std(ddof=1)),
    }


def run_builtin_tau_reset(
    tau, observations, day_ends, *, gas_positions=1, swap_fee_rate=FEE,
    close_at_end=False, reinvest_fees=True,
):
    strategy = TauResetStrategy(
        TauResetParams(TAU=tau, INITIAL_BALANCE=INITIAL_WEALTH),
        token0_decimals=6, token1_decimals=18, tick_spacing=SPACING,
    )
    return run_fractal_strategy(
        strategy, observations, day_ends, gas_positions=gas_positions,
        swap_fee_rate=swap_fee_rate, close_at_end=close_at_end, reinvest_fees=reinvest_fees,
    )


def run_fractal_strategy(
    strategy, observations, day_ends, *, gas_positions, swap_fee_rate, close_at_end, reinvest_fees=True,
):
    entity = strategy.get_entity("UNISWAP_V3")
    entity.pool_fee_rate = swap_fee_rate
    # The first call deposits cash. Open at the first swap price in both experiments.
    strategy.step(observations[0])
    equity, entry_indices, completed_equity = [INITIAL_WEALTH], [], [INITIAL_WEALTH]
    gas = earned_fees = fee_reserve = 0.0
    first_range = None
    for i, observation in enumerate(observations):
        state = observation.states["UNISWAP_V3"]
        entity.gas_cost_per_mint = gas_positions * 430_000 * 20e-9 * state.price
        entity.gas_cost_per_burn = gas_positions * 215_000 * 20e-9 * state.price
        old_entry, old_cash = entity.internal_state.price_init, entity.internal_state.cash
        strategy.step(observation)
        position = entity.internal_state
        if position.price_init != old_entry:
            gas += entity.gas_cost_per_mint
            if old_entry:
                gas += entity.gas_cost_per_burn
                if swap_fee_rate == 0:
                    completed_equity.append(entity.balance + entity.gas_cost_per_mint)
            else:
                first_range = [position.price_lower, position.price_upper]
            entry_indices.append(i)
        else:
            # A reset occurs on or outside the active bounds, where Fractal pays no LP fee.
            accrued = position.cash - old_cash
            earned_fees += accrued
            if not reinvest_fees:
                # Preserve the operating cash balance, including the native mint-gas debit.
                position.cash = old_cash
                fee_reserve += accrued
        equity.append(entity.balance + fee_reserve)
    if not entry_indices or entry_indices[0] != 0:
        raise ArithmeticError("Fractal did not open the initial position at the first swap")
    ledger = strategy.execution_ledger
    if close_at_end:
        ledger.set_context(timestamp=observations[-1].timestamp, entity_name="UNISWAP_V3")
        entity.execute(Action("close_position", {}))
        gas += entity.gas_cost_per_burn
        equity[-1] = entity.balance + fee_reserve
    result = {
        "tau": strategy.params["TAU"], "entry_swap_indices": entry_indices, "initial_range": first_range,
        "epochs": len(entry_indices), "resets": len(entry_indices) - 1,
        "earned_fees": earned_fees, "gas": gas, "swap_fees": ledger.total_fees_paid,
        "turnover": ledger.total_traded_notional / INITIAL_WEALTH,
        **path_metrics(np.array(equity), day_ends + 1),
    }
    if not reinvest_fees:
        result.update(working_capital=entity.balance, fee_reserve=fee_reserve)
    if swap_fee_rate == 0 and len(entry_indices) > 1:
        result["positive_reallocations_pct"] = float(
            100 * np.count_nonzero(np.diff(completed_equity) > 0) / (len(entry_indices) - 1)
        )
    return result


def builtin_observations(prices, volume, times, means, variances, grid):
    # Convert the fitted capital of the endpoint's bucket to on-chain L.
    bins = bucket(prices[1:])[:, None]
    p0, p1 = prices[:-1, None], prices[1:, None]
    pool_values = pool_bucket_values(p0, p1, bins, means, variances, grid)
    x, y = amounts_per_liquidity(p0, WIDTH * bins, WIDTH * (bins + 1))
    available = means != MISSING
    active_liquidity = np.r_[0, np.where(available, (1e12 * pool_values / (p0 * x + y))[:, 0], 0)]
    pool_fees = np.r_[0, np.where(available & (means != -3), volume[1:] * FEE, 0)]
    return [
        Observation(datetime.fromtimestamp(int(t), timezone.utc), {"UNISWAP_V3": UniswapV3LPGlobalState(
            price=float(p), volume=float(v), fees=float(f), liquidity=float(liq),
        )})
        for t, p, v, f, liq in zip(times, prices, volume, pool_fees, active_liquidity, strict=True)
    ]


def tau_for_width(width, price):
    return math.asinh(width / (2 * price)) / (SPACING * math.log1p(0.0001))


def builtin_control(prices, observations, day_ends):
    initial_width = (2 * TAU + 1) * WIDTH
    same_width_tau = tau_for_width(initial_width, prices[0])
    return {
        "strategy": f"{TauResetStrategy.__module__}.{TauResetStrategy.__qualname__}",
        "fractal_defi": version("fractal-defi"), "author_commit": SOURCE_COMMIT, "input_sha256": INPUT_FILES,
        "start": "2024-09-01", "end_exclusive": "2024-10-01", "start_capital": INITIAL_WEALTH,
        "retained_swaps": len(prices), "tick_spacing": SPACING, "swap_fee_rate": FEE,
        "gas_gwei": 20, "mint_gas_units": 430_000, "burn_gas_units": 215_000,
        "paper_bucket_width": WIDTH, "paper_initial_range_width": initial_width,
        "runs": {
            "same_tau": run_builtin_tau_reset(TAU, observations, day_ends),
            "same_initial_range_width": run_builtin_tau_reset(same_width_tau, observations, day_ends),
        },
    }


def write_strategy_comparison(path, parameter, config_fields, publication, runs):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((parameter, *config_fields.values(), "metric", "publication", "fractal", "fractal_minus_publication"))
        for key, published in publication.items():
            run = runs[key]
            config = [run.get(field) for field in config_fields]
            for metric, reference in zip(METRICS, published, strict=True):
                value = run.get(metric)
                diff = None if value is None or reference is None else value - reference
                writer.writerow((key, *config, metric, reference, value, diff))
            run["publication"] = dict(zip(METRICS, published, strict=True))
    return {str(key): run for key, run in runs.items()}


def compare_builtin(out, prices, observations, day_ends, *, input_details=None):
    hold = path_metrics(INITIAL_WEALTH * prices / prices[0], day_ends)
    if input_details is None:
        input_details = {"author_commit": SOURCE_COMMIT, "input_sha256": INPUT_FILES}
    results = {
        "strategy": f"{TauResetStrategy.__module__}.{TauResetStrategy.__qualname__}",
        "fractal_defi": version("fractal-defi"), **input_details,
        "start": "2024-09-01", "end_exclusive": "2024-10-01", "start_capital": INITIAL_WEALTH,
        "retained_swaps": len(prices), "initial_price": float(prices[0]), "tick_spacing": SPACING,
        "paper_bucket_width": WIDTH, "pool_fee_rate": FEE, "own_swap_fee_rate": 0.0, "gas_gwei": 20,
        "gas_units_per_paper_bucket": {"open": 430_000, "close": 215_000},
        "final_position_closed": True,
        "range_match": "Match initial full width; stock Fractal deploys liquidity across the symmetric range.",
        "tables": {},
    }
    no_buffer = None
    for table, publication, parameter in ((3, TABLE3, "tau_paper"), (4, TABLE4, "eta_down_paper")):
        comparisons = {}
        for key in publication:
            if key == "B&H":
                continue
            funded, buffer = (2 * key + 1, 0) if table == 3 else (2 * TAU + 1, key)
            width = (funded + buffer) * WIDTH
            if no_buffer is not None and table == 4 and key == 0:
                run = no_buffer
            else:
                run = run_builtin_tau_reset(
                    tau_for_width(width, prices[0]), observations, day_ends,
                    gas_positions=funded, swap_fee_rate=0.0, close_at_end=True,
                )
            if table == 3 and key == TAU:
                no_buffer = run
            comparisons[key] = {**run, "initial_width": width, "gas_positions": funded}
            print(f"Table {table}, {parameter}={key}: {run['terminal']:.2f} USDC, {run['epochs']} epochs", flush=True)
        comparisons["B&H"] = dict(hold)
        results["tables"][f"table{table}"] = write_strategy_comparison(
            out / f"table{table}_builtin.csv", parameter, {"tau": "tau_fractal", "initial_width": "initial_width"},
            publication, comparisons,
        )
    store_json(out / "fractal_builtin_comparison.json", results)


def compare_lower_buffer(out, prices, observations, day_ends):
    runs = {"B&H": path_metrics(INITIAL_WEALTH * prices / prices[0], day_ends)}
    price_buckets = bucket(prices)
    for eta in TABLE4:
        if eta == "B&H":
            continue
        strategy = LowerBufferTauResetStrategy(
            TauResetParams(TAU=TAU, INITIAL_BALANCE=INITIAL_WEALTH),
            bucket_width=WIDTH, lower_buffer=eta, token0_decimals=6, token1_decimals=18, tick_spacing=SPACING,
        )
        run = run_fractal_strategy(
            strategy, observations, day_ends, gas_positions=2 * TAU + 1, swap_fee_rate=0.0, close_at_end=True,
        )
        np.testing.assert_array_equal(run["entry_swap_indices"], epoch_starts(price_buckets, eta))
        if run["epochs"] != TABLE4[eta][0]:
            raise ValueError(f"Unexpected epoch count for η={eta}")
        low, high = run["initial_range"]
        runs[eta] = {
            **run, "initial_funded_lower": low, "initial_funded_upper": high, "initial_reset_lower": low - eta * WIDTH,
        }
        print(f"Lower buffer η={eta}: {run['terminal']:.2f} USDC, {run['epochs']} epochs", flush=True)

    comparison = write_strategy_comparison(
        out / "table4_lower_buffer.csv", "eta_down",
        {name: name for name in ("initial_funded_lower", "initial_funded_upper", "initial_reset_lower")}, TABLE4, runs,
    )
    store_json(out / "fractal_lower_buffer_comparison.json", {
        "strategy": f"{LowerBufferTauResetStrategy.__module__}.{LowerBufferTauResetStrategy.__qualname__}",
        "base_strategy": f"{TauResetStrategy.__module__}.{TauResetStrategy.__qualname__}",
        "fractal_defi": version("fractal-defi"), "author_commit": SOURCE_COMMIT, "input_sha256": INPUT_FILES,
        "start": "2024-09-01", "end_exclusive": "2024-10-01", "start_capital": INITIAL_WEALTH,
        "retained_swaps": len(prices), "initial_price": float(prices[0]), "tau": TAU, "bucket_width": WIDTH,
        "pool_fee_rate": FEE, "own_swap_fee_rate": 0.0, "gas_gwei": 20,
        "gas_units": {"open": 430_000 * (2 * TAU + 1), "close": 215_000 * (2 * TAU + 1)},
        "last_position_closed": True, "comparison": comparison,
    })


def notebook_export_gas(prices, starts, tau):
    # Cell 38 stores opening and closing gas in the same column. A one-pair
    # epoch overwrites its opening charge with the closing charge in the export.
    ends = np.r_[starts[1:], len(prices) - 1]
    overwritten = starts[ends - starts == 1]
    return float((prices[overwritten] * (430_000 * 20e-9 * (2 * tau + 1))).sum())


def skipped_mark_example(prices, times, transactions, buckets, starts, means):
    # Find a fall with no fit followed by a rise with a zero-fee fit, all within
    # one epoch below the bottom funded range. The whole position holds WETH.
    epoch = np.repeat(starts, np.diff(np.r_[starts, len(prices)]))
    lower = WIDTH * (buckets[epoch[:-2]] - TAU)
    candidates = np.flatnonzero(
        (means[:-1] == MISSING) & (means[1:] == -3) & (epoch[:-2] == epoch[2:]) &
        (prices[1:-1] < prices[:-2]) & (prices[2:] > prices[1:-1]) &
        (np.maximum(prices[:-2], prices[2:]) <= lower)
    )
    i = candidates[np.argmin(prices[candidates + 1] / prices[candidates])]
    p0, p1, p2 = prices[i:i + 3]
    return {
        "zero_based_swap_indices": list(range(int(i), int(i) + 3)),
        "timestamps_utc": [datetime.fromtimestamp(int(t), timezone.utc).isoformat() for t in times[i:i + 3]],
        "transactions": transactions[i:i + 3].tolist(),
        "prices": [p0, p1, p2], "funded_range_lower": float(lower[i]),
        "fit_means": means[i:i + 2].tolist(), "fees": 0.0,
        "same_initial_value": 1000.0,
        "paper_values": [1000.0, 1000.0, 1000 * p2 / p1],
        "continuous_mark_values": [1000.0, 1000 * p1 / p0, 1000 * p2 / p0],
    }


def compare(prices, volume, times, day_ends, marks, tau, eta, folder, cex, means, variances, grid):
    starts = epoch_starts(marks.buckets, eta, tau=tau)
    distributions, future_minutes = allocations(folder, cex, times[starts], True, tau=tau)
    weights = position_weights(distributions)[-1]
    equity, principal, fees, gas, ending_equity = run(prices, marks, starts, weights, tau, means, variances, grid)
    reconciliation = {}
    if tau == TAU:
        ref_capital, ref_fees, ref_gas = evaluate(prices, volume, starts, distributions, means, variances, reinvest=True)
        for field, a, b in (
            ("principal", principal[0, 1:], ref_capital[:, -1]),
            ("fees", fees[0, 1:], ref_fees[:, -1]),
            ("gas", gas[1:], ref_gas),
        ):
            np.testing.assert_allclose(a, b, rtol=0, atol=0.005)
            reconciliation[field] = float(np.max(np.abs(a - b)))
    metrics = {}
    export_gas = float(gas.sum()) - notebook_export_gas(prices, starts, tau)
    for i, mode in enumerate(MODES):
        completed_resets = ending_equity[:len(starts) - 1, i]
        positive = np.count_nonzero(np.diff(np.r_[INITIAL_WEALTH, completed_resets]) > 0)
        metrics[mode] = {
            "epochs": len(starts), "resets": len(starts) - 1,
            "positive_reallocations_pct": float(100 * positive / (len(starts) - 1)) if len(starts) > 1 else None,
            "gas": float(gas.sum()),
            "gas_notebook_export": export_gas,
            "terminal_principal": float(principal[i, -1]),
            "reinvested_fees": float(fees[i, :starts[-1] + 1].sum()),
            "earned_fees": float(fees[i].sum()),
            "inventory_pnl": float(equity[i, -1] - INITIAL_WEALTH - fees[i].sum() + gas.sum()),
            "principal_mdd_pct": drawdown(principal[i]),
            **path_metrics(equity[i], day_ends),
        }
    return {
        **metrics, "future_minute_epochs": future_minutes, "epoch_start_indices": starts.tolist(),
        "epoch_end_equity": dict(zip(MODES, ending_equity.T.tolist(), strict=True)),
        "daily_equity": dict(zip(MODES, equity[:, day_ends].tolist(), strict=True)),
        "daily_principal": dict(zip(MODES, principal[:, day_ends].tolist(), strict=True)),
        "max_abs_error_vs_author_port": reconciliation,
    }


def write_table(out, name, publication, runs, hold, parameter, principal_columns):
    comparison = {}
    with (out / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((parameter, "metric", "publication", *MODES,
                         "paper_on_publication_basis", "paper_on_publication_basis_minus_publication"))
        for key, published in publication.items():
            published = dict(zip(METRICS, published, strict=True))
            modes = runs.get(key, {})
            if key == "B&H":
                modes = {mode: hold for mode in MODES}
            comparable = dict(modes.get("paper", {}))
            if "gas_notebook_export" in comparable:
                comparable["gas"] = comparable["gas_notebook_export"]
                comparable["mdd_pct"] = comparable["principal_mdd_pct"]
            if comparable and key in principal_columns:
                comparable["terminal"] = comparable["terminal_principal"]
                comparable["annual_return_pct"] = annual_return(comparable["terminal"])
            diffs = {}
            for metric, paper_value in published.items():
                values = [modes.get(mode, {}).get(metric) for mode in MODES]
                like_value = comparable.get(metric)
                difference = None if paper_value is None or like_value is None else like_value - paper_value
                diffs[metric] = difference
                writer.writerow((key, metric, paper_value, *values, like_value, difference))
            comparison[str(key)] = {
                "publication": published, "paper_on_publication_basis": {key: comparable.get(key) for key in METRICS},
                "paper_on_publication_basis_minus_publication": diffs, **modes,
            }
    return comparison


def load_september_inputs(folder, swaps):
    assert_digest(swaps, INPUT_FILES["swaps"])
    assert_digest(folder / EXPORT, INPUT_FILES["export"])
    assert_digest(folder / CACHE_FIT, INPUT_FILES["fits"])
    frame, raw_count = september_swaps(swaps, include_transaction=True)
    (prices,) = sheet_columns(folder / EXPORT, "Sheet1", ["Price"])
    historical, _, mu, var = sheet_columns(folder / CACHE_FIT, "Sheet1", [0, 1, 2, 3])
    np.testing.assert_allclose(prices, frame.price.to_numpy(), rtol=CSV_PRICE_RTOL)
    np.testing.assert_allclose(frame.amount0.abs().to_numpy()[1:] * FEE, historical[1:], rtol=1e-9, atol=1e-10)
    days = (frame.index.to_numpy() - START) // 86_400
    np.testing.assert_array_equal(np.unique(days), np.arange((END - START) // 86_400))
    day_ends = np.r_[np.flatnonzero(np.diff(days)), len(frame) - 1]
    return frame, raw_count, prices, mu, var, day_ends


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    parser.add_argument("--cex", type=Path, default=Path("data/raw/author_port"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/urusov_tables"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--builtin-only", action="store_true", help="Run the two original stock Fractal controls")
    mode.add_argument("--compare-builtin", action="store_true", help="Compare stock TauResetStrategy with Tables 3 and 4")
    mode.add_argument("--compare-lower-buffer", action="store_true", help="Reproduce Table 4's lower-buffer rule")
    args = parser.parse_args()
    pool = args.authors_checkout / "USDC_ETH_005"
    folder = pool / "tau_5"
    frame, raw_count, prices, mu, var, day_ends = load_september_inputs(folder, args.author_swaps)
    times, volume = frame.index.to_numpy(), frame.amount0.abs().to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)
    grid = profiles()
    observations = builtin_observations(prices, volume, times, mu[1:], var[1:], grid)
    if args.compare_lower_buffer:
        compare_lower_buffer(args.out, prices, observations, day_ends)
        return
    if args.compare_builtin:
        compare_builtin(args.out, prices, observations, day_ends)
        return
    native = builtin_control(prices, observations, day_ends)
    store_json(args.out / "fractal_builtin_tau_reset.json", native)
    for key, run in native["runs"].items():
        print(f"Built-in TauResetStrategy, {key}: {run['terminal']:.2f} USDC, {run['resets']} resets", flush=True)
    if args.builtin_only:
        return
    hold = path_metrics(INITIAL_WEALTH * prices / prices[0], day_ends)
    marks = FractalMarks(prices)

    table4 = {}
    for eta in range(0, 41, 5):
        result = compare(prices, volume, times, day_ends, marks, TAU, eta, folder, args.cex, mu[1:], var[1:], grid)
        if result["paper"]["epochs"] != TABLE4[eta][0]:
            raise ValueError(f"Unexpected epoch count for η={eta}")
        table4[eta] = result
        print(f"Table 4, η={eta}: " + ", ".join(f"{mode}={result[mode]['terminal']:.2f}" for mode in MODES), flush=True)
    table4[35]["skipped_mark_example"] = skipped_mark_example(
        prices, times, frame["transaction.id"].to_numpy(), marks.buckets, table4[35]["epoch_start_indices"], mu[1:],
    )

    table3 = {5: table4[0]}
    available = {1: pool / "other/tau_1", **{tau: pool / f"tau_{tau}" for tau in (2, 5, 10)}}
    for tau in (1, 2, 10):
        folder = available[tau]
        assert_digest(folder / CACHE_FIT, INPUT_FILES["fits"])
        result = compare(prices, volume, times, day_ends, marks, tau, 0, folder, args.cex, mu[1:], var[1:], grid)
        if result["paper"]["epochs"] != TABLE3[tau][0]:
            raise ValueError(f"Unexpected epoch count for τ={tau}")
        table3[tau] = result
        print(f"Table 3, τ={tau}: " + ", ".join(f"{mode}={result[mode]['terminal']:.2f}" for mode in MODES), flush=True)

    metadata = {
        "fractal_defi": version("fractal-defi"), "author_commit": SOURCE_COMMIT,
        "start": "2024-09-01", "end_exclusive": "2024-10-01", "pool": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640",
        "capital": INITIAL_WEALTH, "price_bucket_width": WIDTH, "pool_fee_rate": FEE,
        "raw_swaps": raw_count, "retained_swaps": len(times), "missing_fits": int(np.count_nonzero(mu[1:] == MISSING)),
        "lrf_zero_fee": int(np.count_nonzero(mu[1:] == -3)), "input_sha256": INPUT_FILES,
        "cex_sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in sorted(args.cex.glob("*_F.csv"))},
        "model_sha256": {
            tau: {name: sha256((folder / name).read_bytes()).hexdigest() for name in model_files(tau)}
            for tau, folder in available.items()
        },
    }
    for name, parameter, publication, runs, principal_columns in (
        ("table4", "eta_down", TABLE4, table4, (0,)),
        ("table3", "tau", TABLE3, table3, (1, 2, 5, 10)),
    ):
        comparison = write_table(args.out, name, publication, runs, hold, parameter, principal_columns)
        store_json(args.out / f"{name}.json", {
            "inputs": metadata, "comparison": comparison,
            "publication_basis": {
                "parameter": parameter, "terminal_excludes_last_epoch_fees_for": principal_columns,
                "gas": "exported in notebook", "mdd": "working capital before current epoch fees",
                "sharpe": "sample standard deviation of simple daily equity returns, UTC closes",
            },
            "epoch_audit": {
                key: {k: v for k, v in result.items() if k not in MODES}
                for key, result in runs.items()
            },
        })


if __name__ == "__main__":
    main()
