"""Reconcile the September 2024 Fractal–Urusov capital gap at lower buffer 35."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from author_fee_model import MISSING, pool_bucket_values, position_weights, profiles
from fractal.strategies.tau_reset_strategy import TauResetParams
from reproduce_urusov_tables import (
    FractalMarks, builtin_observations, load_september_inputs, run, run_fractal_strategy, settle_fixed,
)
from run_author_2026 import allocations
from tau_reset.chain import read_json, store_json
from tau_reset.replay import SPACING, assert_digest
from tau_reset.strategy import LowerBufferTauResetStrategy
from verify_paper_baseline import FEE, INITIAL_WEALTH, INPUT_FILES, SOURCE_COMMIT, TAU, WIDTH, epoch_starts


BUFFER = 35
ALLOCATIONS = ("single", "11_equal_capital", "11_ensemble")
FEE_MODELS = ("fractal", "paper")
MARKS = ("all", "skip")
N_BINS = 2 * TAU + 1
REFERENCE_DIR = Path("experiments/results/urusov_tables")


def epoch_result(start, end, opening, terminal, fees, open_gas, close_gas, missing):
    return {
        "start": int(start), "end": int(end), "starting_capital": float(opening),
        "terminal": float(terminal), "earned_fees": float(fees),
        "gas": float(open_gas + close_gas), "missing_profiles": int(missing),
        "inventory_pnl": float(terminal - opening - fees + open_gas + close_gas),
    }


def summarize(epochs):
    return {
        "terminal": epochs[-1]["terminal"], "epochs": epochs,
        **{field: sum(epoch[field] for epoch in epochs) for field in ("earned_fees", "gas", "inventory_pnl")},
    }


def fixed_controls(prices, marks, starts, ensemble, observations, means, variances, grid):
    # One extra control includes opening gas in the mint, as Fractal does.
    cases = [(*case, "gas_before_mint") for case in product(ALLOCATIONS, FEE_MODELS, MARKS)]
    cases.append(("single", "fractal", "all", "gas_after_mint"))
    epochs = {case: [] for case in cases}
    for i, (start, end) in enumerate(zip(starts, np.r_[starts[1:], len(prices) - 1], strict=True)):
        path = prices[start:end + 1]
        bins = marks.buckets[start] + np.arange(-TAU, TAU + 1)
        p0, p1 = path[:-1, None], path[1:, None]
        x, y = marks.amounts(start, end + 1, bins)
        values = x * path[:, None] + y
        valid = means[start:end] != MISSING
        allowed = valid & (means[start:end] != -3)
        fitted_values = pool_bucket_values(p0, p1, bins, means[start:end], variances[start:end], grid)
        pool_liquidity = fitted_values / values[:-1]
        fee_per_liq = FEE * (p1 * np.maximum(np.diff(x, axis=0), 0) + np.maximum(np.diff(y, axis=0), 0))
        quote_fees, active_pool = np.array([
            (state.fees, state.liquidity / 1e12)
            for state in (obs.states["UNISWAP_V3"] for obs in observations[start + 1:end + 1])
        ]).T
        low, high = WIDTH * bins, WIDTH * (bins + 1)
        inside_bin = (p1 > low) & (p1 < high)
        inside_position = (p1[:, 0] > low[0]) & (p1[:, 0] < high[-1])
        weights = {
            # This split is exactly one continuous position: the same L in every bin.
            "single": values[0] / values[0].sum(),
            "11_equal_capital": np.full(N_BINS, 1 / N_BINS),
            "11_ensemble": ensemble[i],
        }
        open_gas = 430_000 * 20e-9 * N_BINS * path[0]
        close_gas = 215_000 * 20e-9 * N_BINS * path[-1]
        # Fixed-L skip is an explicit counterfactual: omit only the failed transitions' marks.
        skipped_value_per_liq = np.diff(values, axis=0)[~valid].sum(axis=0)
        for case, history in epochs.items():
            allocation, fee_model, mark, gas_timing = case
            opening = history[-1]["terminal"] if history else INITIAL_WEALTH
            capital = opening - open_gas if gas_timing == "gas_before_mint" else opening
            held = settle_fixed(path, bins, x, y, values, weights[allocation], capital)
            if fee_model == "paper":
                fees = (np.minimum(held, pool_liquidity) * fee_per_liq)[allowed].sum()
            else:
                # Fractal's endpoint fee formula in human L units. The stock replay below
                # checks the result, including the library's Q96 liquidity calculation.
                active_own = inside_position * held[0] if allocation == "single" else inside_bin @ held
                denominator = active_pool + active_own
                share = np.divide(active_own, denominator, out=np.zeros_like(active_own), where=denominator > 0)
                fees = quote_fees @ share
            principal = values[-1] @ held
            if mark == "skip":
                principal -= skipped_value_per_liq @ held
            if gas_timing == "gas_after_mint":
                principal -= open_gas
            history.append(epoch_result(
                start, end, opening, principal - close_gas + fees, fees, open_gas, close_gas,
                np.count_nonzero(~valid),
            ))
    return {"_".join(case): summarize(history) for case, history in epochs.items()}


def paper_controls(prices, marks, starts, weights, mu, var, grid):
    equity, _, fees, _, _ = run(prices, marks, starts, weights, TAU, mu, var, grid)
    results = {}
    for i, mark in enumerate(("skip", "all")):
        history = []
        for start, end in zip(starts, np.r_[starts[1:], len(prices) - 1], strict=True):
            history.append(epoch_result(
                start, end, equity[i, start], equity[i, end], fees[i, start + 1:end + 1].sum(),
                430_000 * 20e-9 * N_BINS * prices[start], 215_000 * 20e-9 * N_BINS * prices[end],
                np.count_nonzero(mu[start:end] == MISSING),
            ))
        results[f"11_ensemble_paper_{mark}_resize"] = summarize(history)
    return results


def assert_result(actual, expected):
    fields = ("terminal", "earned_fees", "gas")
    np.testing.assert_allclose([actual[k] for k in fields], [expected[k] for k in fields], atol=0.005, rtol=0)


def bridge(results, publication):
    changes = (
        ("Fractal, one position", "single_fractal_all_gas_after_mint"),
        ("Deduct opening gas before sizing", "single_fractal_all_gas_before_mint"),
        ("Use the authors' fee model", "single_paper_all_gas_before_mint"),
        ("Allocate equal capital to 11 bins", "11_equal_capital_paper_all_gas_before_mint"),
        ("Apply the ensemble weights", "11_ensemble_paper_all_gas_before_mint"),
        ("Resize to the epoch weights before each swap", "11_ensemble_paper_all_resize"),
        ("Skip revaluation when a fit is missing", "11_ensemble_paper_skip_resize"),
    )
    rows = []
    for name, scenario in changes:
        result = results[scenario]
        row = {field: result[field] for field in ("terminal", "earned_fees", "inventory_pnl", "gas")}
        row.update({"change": name, "scenario": scenario})
        row["delta_terminal"] = row["terminal"] - rows[-1]["terminal"] if rows else None
        rows.append(row)
    rows.append({
        "change": "Publication precision", "scenario": "publication",
        "terminal": publication, "delta_terminal": publication - rows[-1]["terminal"],
    })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    parser.add_argument("--cex", type=Path, default=Path("data/raw/author_port"))
    parser.add_argument("--references", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--out", type=Path, default=REFERENCE_DIR)
    args = parser.parse_args()
    folder = args.authors_checkout / "USDC_ETH_005/tau_5"
    stored = read_json(args.references / "table4.json")
    stored_results = stored["comparison"][str(BUFFER)]
    library = read_json(args.references / "fractal_lower_buffer_comparison.json")["comparison"][str(BUFFER)]
    for file, digest in stored["inputs"]["cex_sha256"].items():
        assert_digest(args.cex / file, digest)
    for file, digest in stored["inputs"]["model_sha256"][str(TAU)].items():
        assert_digest(folder / file, digest)
    frame, _, prices, mu, var, day_ends = load_september_inputs(folder, args.author_swaps)
    times, volume = frame.index.to_numpy(), frame.amount0.abs().to_numpy()
    marks, grid = FractalMarks(prices), profiles()
    starts = epoch_starts(marks.buckets, BUFFER)
    np.testing.assert_array_equal(starts, library["entry_swap_indices"])
    np.testing.assert_array_equal(starts, stored["epoch_audit"][str(BUFFER)]["epoch_start_indices"])
    allocations_by_epoch, future = allocations(folder, args.cex, times[starts], True)
    ensemble = position_weights(allocations_by_epoch)[-1]
    mu, var = mu[1:], var[1:]
    observations = builtin_observations(prices, volume, times, mu, var, grid)
    strategy = LowerBufferTauResetStrategy(
        TauResetParams(TAU=TAU, INITIAL_BALANCE=INITIAL_WEALTH),
        bucket_width=WIDTH, lower_buffer=BUFFER, token0_decimals=6, token1_decimals=18, tick_spacing=SPACING,
    )
    actual_library = run_fractal_strategy(
        strategy, observations, day_ends, gas_positions=N_BINS, swap_fee_rate=0.0, close_at_end=True,
    )
    fixed = fixed_controls(prices, marks, starts, ensemble, observations, mu, var, grid)
    dynamic = paper_controls(prices, marks, starts, ensemble, mu, var, grid)
    assert_result(actual_library, library)
    assert_result(fixed["single_fractal_all_gas_after_mint"], actual_library)
    assert_result(fixed["11_ensemble_paper_all_gas_before_mint"], stored_results["fixed_liquidity"])
    assert_result(dynamic["11_ensemble_paper_all_resize"], stored_results["continuous_mark"])
    assert_result(dynamic["11_ensemble_paper_skip_resize"], stored_results["paper"])
    scenarios = {**fixed, **dynamic}
    rows = bridge(scenarios, stored_results["publication"]["terminal"])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "buffer35_attribution.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    store_json(args.out / "buffer35_attribution.json", {
        "lower_buffer": BUFFER, "tau": TAU, "retained_swaps": len(prices), "input_sha256": INPUT_FILES,
        "author_commit": SOURCE_COMMIT, "entry_swap_indices": starts.tolist(),
        "cex_sha256": stored["inputs"]["cex_sha256"], "model_sha256": stored["inputs"]["model_sha256"][str(TAU)],
        "missing_profiles": int(np.count_nonzero(mu == MISSING)), "future_minute_epoch_count": future,
        "library_reference": {field: actual_library[field] for field in ("terminal", "earned_fees", "gas")},
        "ensemble_weights": ensemble.tolist(), "scenarios": scenarios, "bridge": rows,
    })
    for row in rows:
        delta = row["delta_terminal"]
        effect = f" ({delta:+,.2f})" if delta is not None else ""
        print(f"{row['change']}: {row['terminal']:,.2f} USDC{effect}", flush=True)


if __name__ == "__main__":
    main()
