"""Attribute the Table 2 fee gap using archived swaps and saved author-side controls."""

import argparse
from collections import defaultdict
import csv
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fractal.core.entities import UniswapV3LPConfig, UniswapV3LPEntity, UniswapV3LPGlobalState
from fractal.loaders.onchain import UniswapV3SwapsLoader
from fractal.strategies.tau_reset_strategy import TauResetParams

from author_fee_model import MISSING
from compare_fractal_onchain import ArchivedSwapTransport, load_swaps, swap_observations
from compare_uniform_table2 import PUBLISHED, native_fees
from reproduce_urusov_tables import FractalMarks, run_fractal_strategy
from run_author_2026 import CACHE_FIT, EXPORT
from tau_reset.chain import V3, decode, read_json, signed, store_json
from tau_reset.replay import Q96, SPACING, assert_digest, input_span
from tau_reset.simulate import events
from tau_reset.strategy import LowerBufferTauResetStrategy
from verify_paper_baseline import (
    CSV_PRICE_RTOL, FEE, INITIAL_WEALTH, INPUT_FILES, WIDTH, epoch_starts, september_swaps, sheet_columns,
)


RESULTS = Path("experiments/results/fractal_onchain_september_2024")
SAVED_CONTROLS = Path("experiments/results/urusov_tables/table2_fee_attribution.json")


def match_author_liquidity(raw, trades):
    archive = ArchivedSwapTransport(raw)
    logs = archive.logs({
        "fromBlock": hex(archive.first["block"]), "toBlock": hex(archive.last["block"]),
        "address": V3, "topics": [UniswapV3SwapsLoader.SWAP_TOPIC],
    })
    by_swap = defaultdict(list)
    for log in logs:
        a0, a1, _, liquidity, _ = decode(log["data"])
        key = (log["transactionHash"], int(log["blockTimestamp"], 16), signed(a0))
        by_swap[key].append((signed(a1) / 1e18, liquidity))
    active_liquidity, identical_matches = [], 0
    for time, a0, a1, tx, _ in trades.itertuples(name=None):
        entries = by_swap[(tx, time, round(a0 * 1e6))]
        matches = [liq for weth, liq in entries if math.isclose(a1, weth, rel_tol=1e-11, abs_tol=1e-16)]
        if len(set(matches)) != 1:
            raise ValueError(f"Could not determine a unique on-chain L for {tx} at {time}")
        active_liquidity.append(matches[0])
        identical_matches += len(matches) > 1
    return active_liquidity, identical_matches


def fixed_grid(marks, prices, observations):
    results = {}
    for tau in PUBLISHED:
        starts = epoch_starts(marks.buckets, 0, tau=tau)
        weights = np.full(2 * tau + 1, 1 / (2 * tau + 1))
        results[tau] = {
            **native_fees(prices, marks, observations, starts, tau, weights),
            "epochs": len(starts),
        }
    return results


def single_on_grid(tau, observations, day_ends):
    strategy = LowerBufferTauResetStrategy(
        TauResetParams(TAU=tau, INITIAL_BALANCE=INITIAL_WEALTH), bucket_width=WIDTH, lower_buffer=0,
        token0_decimals=6, token1_decimals=18, tick_spacing=SPACING,
    )
    return run_fractal_strategy(
        strategy, observations, day_ends, gas_positions=2 * tau + 1,
        swap_fee_rate=0.0, close_at_end=True, reinvest_fees=False,
    )


def stock_positions(prices, detail):
    """Recover the stock positions from their recorded opening indices and working cash."""
    run = detail["fractal"]
    gas_positions = 2 * detail["tau_paper"] + 1
    entity = UniswapV3LPEntity(UniswapV3LPConfig(pool_fee_rate=0.0, token0_decimals=6, token1_decimals=18))
    entity.action_deposit(INITIAL_WEALTH)
    positions = []
    for i in run["entry_swap_indices"]:
        p = float(prices[i])
        entity.update_state(UniswapV3LPGlobalState(price=p))
        if entity.is_position:
            entity.gas_cost_per_burn = gas_positions * 215_000 * 20e-9 * p
            entity.action_close_position()
        low = p * 1.0001 ** (-run["tau"] * SPACING)
        high = p * 1.0001 ** (run["tau"] * SPACING)
        entity.gas_cost_per_mint = gas_positions * 430_000 * 20e-9 * p
        entity.action_open_position(entity.internal_state.cash, low, high)
        positions.append((low, high, entity.internal_state.liquidity * 1e12))
    entity.update_state(UniswapV3LPGlobalState(price=float(prices[-1])))
    entity.gas_cost_per_burn = gas_positions * 215_000 * 20e-9 * prices[-1]
    entity.action_close_position()
    np.testing.assert_allclose(entity.balance, run["working_capital"], atol=1e-6, rtol=0)
    return positions


def inside_swap_fees(parts, token, low_sqrt, high_sqrt, lp):
    net = 0.0
    for start, end, hist, fee, _ in parts:
        if start == end:
            portion = float(low_sqrt < start < high_sqrt)
        else:
            a, b = sorted((start, end))
            a, b = max(a, low_sqrt), min(b, high_sqrt)
            portion = input_span(a, b, token == 0) / input_span(start, end, token == 0) if b > a else 0.0
        net += fee * portion * lp / (hist + lp)
    return net


def check_endpoint_fees(processed, swaps, prices, inputs, native):
    verified = read_json(processed / "verified.json")
    if verified["raw_manifest_sha256"] != native["raw_manifest_sha256"]:
        raise ValueError("The replay and stock run must use the same raw archive")
    path = processed / "events.jsonl.gz"
    assert_digest(path, verified["events_sha256"])
    replay_swaps = [row for row in events(path) if row[3] == "swap" and
                    native["first_block"] <= row[0] <= native["last_block"]]
    np.testing.assert_array_equal([row[:2] for row in replay_swaps], swaps[["block", "log_index"]].to_numpy())
    l_hist = swaps.liquidity.to_numpy()
    diagnostics = {}
    for tau in PUBLISHED:
        detail = native["runs"][str(tau)]
        starts = detail["fractal"]["entry_swap_indices"]
        positions = stock_positions(prices, detail)
        # A crossing swap earns for the old position, before the stock reset executes.
        epochs = np.searchsorted(starts, np.arange(1, len(prices)), side="left") - 1
        endpoint_estimated = endpoint_included_share = endpoint_exact = along_path = 0.0
        for i, index in enumerate(epochs, 1):
            low, high, lp = positions[index]
            _, _, _, _, _, _, token, parts = replay_swaps[i]
            dollar_per_unit = 1e-6 if token == 0 else prices[i] / 1e18
            if low < prices[i] < high:
                historical = l_hist[i]
                share = lp / (historical + lp)
                included_share = min(1.0, lp / historical) if historical else 1.0
                pool_fee = FEE * inputs[i]
                endpoint_estimated += pool_fee * share
                endpoint_included_share += pool_fee * included_share
                endpoint_exact += dollar_per_unit * sum(part[3] for part in parts) * share
            along_path += dollar_per_unit * inside_swap_fees(
                parts, token, Q96 * 1e6 / math.sqrt(high), Q96 * 1e6 / math.sqrt(low), lp,
            )
        np.testing.assert_allclose(endpoint_estimated, detail["fractal_lp_fees"], atol=0.01, rtol=0)
        diagnostics[str(tau)] = {
            "stock_endpoint_estimated_pool_fees": endpoint_estimated,
            "endpoint_included_share": endpoint_included_share,
            "endpoint_added_minus_included_share": endpoint_estimated - endpoint_included_share,
            "endpoint_exact_pool_fees": endpoint_exact,
            "path_exact_pool_fees": along_path,
            "endpoint_minus_path_with_same_pool_fees": endpoint_exact - along_path,
        }
    return {"replay_sha256": verified["events_sha256"], "runs": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/september_2024"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed/september_2024"))
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()

    native = read_json(args.out / "table2_builtin.json")
    frozen = read_json(SAVED_CONTROLS)
    assert_digest(args.author_swaps, INPUT_FILES["swaps"])
    trades, _ = september_swaps(args.author_swaps, include_transaction=True)
    author_l, identical_matches = match_author_liquidity(args.raw, trades)
    folder = args.authors_checkout / "USDC_ETH_005/tau_5"
    assert_digest(folder / EXPORT, INPUT_FILES["export"])
    assert_digest(folder / CACHE_FIT, INPUT_FILES["fits"])
    (author_prices,) = sheet_columns(folder / EXPORT, "Sheet1", ["Price"])
    np.testing.assert_allclose(author_prices, trades.price.to_numpy(), rtol=CSV_PRICE_RTOL)
    observed_fees, flag = sheet_columns(folder / CACHE_FIT, "Sheet1", [0, 2])
    author_volume = trades.amount0.abs().to_numpy()
    np.testing.assert_allclose(observed_fees[1:], FEE * author_volume[1:], atol=1e-10, rtol=1e-9)
    # Read the saved eligibility flags only. The new runs always use the logged L.
    eligible = (flag != MISSING) & (flag != -3)
    masked_obs = swap_observations(author_prices, trades.index, author_l, np.where(eligible, author_volume, 0))
    author_marks = FractalMarks(author_prices)
    filtered_grid = fixed_grid(author_marks, author_prices, masked_obs)
    author_obs = swap_observations(author_prices, trades.index, author_l, author_volume)
    author_grid = fixed_grid(author_marks, author_prices, author_obs)
    print(f"Author tape matched to on-chain L for {len(trades):,} swaps", flush=True)

    with TemporaryDirectory() as cache:
        os.environ["DATA_PATH"] = cache
        swaps, timestamps, metadata = load_swaps(args.raw)
    if metadata["raw_manifest_sha256"] != native["raw_manifest_sha256"]:
        raise ValueError("The archive differs from the native Fractal run")
    spot_prices = 1 / swaps.price.to_numpy()
    np.testing.assert_equal(len(spot_prices), native["swaps"])
    inputs = swaps.amount0.clip(lower=0).to_numpy() + swaps.amount1.clip(lower=0).to_numpy() * spot_prices
    spot_obs = swap_observations(spot_prices, timestamps, swaps.liquidity, inputs)
    spot_grid = fixed_grid(FractalMarks(spot_prices), spot_prices, spot_obs)
    day_ends = np.r_[np.flatnonzero(np.diff(timestamps // 86_400)), len(spot_prices) - 1]

    rows, diagnostics = [], {}
    for tau, (published_epochs, published_fees, _) in PUBLISHED.items():
        report = native["runs"][str(tau)]
        exact_author = report["author_export"]["lp_fees"]
        prior = {row["step"]: row["lp_fees"] for row in frozen["scenarios"][str(tau)]["bridge"]}
        same_grid = single_on_grid(tau, spot_obs, day_ends)
        np.testing.assert_allclose(prior["author_export"], exact_author, atol=1e-8, rtol=0)
        np.testing.assert_equal(author_grid[tau]["epochs"], published_epochs)
        np.testing.assert_equal(same_grid["epochs"], spot_grid[tau]["epochs"])
        samples = (
            ("published", published_fees),
            ("author_export_unrounded", exact_author),
            ("full_mark_fixed_l_on_author_inputs", prior["fixed_liquidity"]),
            ("diluted_share_on_author_inputs", prior["diluted_share"]),
            ("observed_pool_fee_on_author_path", prior["observed_volume_on_path"]),
            ("fractal_aggregate_on_author_inputs", prior["observed_volume_at_endpoint"]),
            ("onchain_l_with_author_filter", filtered_grid[tau]["lp_fees"]),
            ("onchain_l_without_author_filter", author_grid[tau]["lp_fees"]),
            ("canonical_swaps_and_spot_price", spot_grid[tau]["lp_fees"]),
            ("single_position_on_dollar_grid", same_grid["earned_fees"]),
            ("stock_tau_reset", report["fractal_lp_fees"]),
        )
        prev = None
        for name, fees in samples:
            rows.append({"tau": tau, "step": name, "lp_fees_usdc": fees,
                         "change_usdc": fees - prev if prev is not None else None})
            prev = fees
        diagnostics[str(tau)] = {
            "same_grid_filtered_author_tape": filtered_grid[tau],
            "same_grid_author_tape": author_grid[tau], "same_grid_spot_tape": spot_grid[tau],
            "single_position_on_dollar_grid": same_grid,
        }
        print(f"tau={tau}: " + ", ".join(f"{name}={fees:.2f}" for name, fees in samples), flush=True)

    path_check = check_endpoint_fees(args.processed, swaps, spot_prices, inputs, native)
    with (args.out / "table2_fee_bridge.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    store_json(args.out / "table2_fee_bridge.json", {
        "raw_manifest_sha256": native["raw_manifest_sha256"], "author_swaps_sha256": INPUT_FILES["swaps"],
        "matched_author_swaps": len(trades), "ambiguous_log_identity_same_liquidity": identical_matches,
        "saved_author_controls": str(SAVED_CONTROLS), "author_flags_sha256": INPUT_FILES["fits"],
        "steps": rows, "diagnostics": diagnostics, "swap_path_check": path_check,
    })


if __name__ == "__main__":
    main()
