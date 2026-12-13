"""Reconcile the September 2024 uniform LP fees in Urusov et al. and Fractal."""

import argparse
import csv
from pathlib import Path

import numpy as np

from author_fee_model import MISSING, fee_coefficients, pool_bucket_values, profiles
from reproduce_urusov_tables import FractalMarks, load_september_inputs, settle_fixed
from run_author_2026 import CACHE_FIT
from tau_reset.chain import read_json, store_json
from verify_paper_baseline import FEE, INITIAL_WEALTH, INPUT_FILES, SOURCE_COMMIT, WIDTH, epoch_starts, sheet_columns


RESULTS = Path("experiments/results/urusov_tables")
STEPS = (
    "author_export",
    "mark_every_swap",
    "fixed_liquidity",
    "diluted_share",
    "observed_volume_on_path",
    "observed_volume_at_endpoint",
)


def total_model_fees(prices, buckets, means, variances, grid, allowed):
    low = np.minimum(buckets[:-1], buckets[1:])
    widths = np.abs(np.diff(buckets)) + 1
    result = np.zeros(len(prices) - 1)
    for width in np.unique(widths[allowed]):
        rows = np.flatnonzero(allowed & (widths == width))
        bins = low[rows, None] + np.arange(width)
        p0, p1 = prices[rows, None], prices[rows + 1, None]
        capital = pool_bucket_values(p0, p1, bins, means[rows], variances[rows], grid)
        result[rows] = (capital * fee_coefficients(p0, p1, bins)).sum(axis=1)
    return result


def fixed_liquidity_fees(prices, marks, starts, tau, mu, var, grid, observed, modeled):
    n_bins = 2 * tau + 1
    weight = np.full(n_bins, 1 / n_bins)
    capital, gas_total = INITIAL_WEALTH, 0.0
    # Columns retain every transition so that all fee-model deltas use the same positions and swap path.
    fees = {key: np.zeros(len(observed)) for key in STEPS[2:]}
    regions = {name: np.zeros(len(observed), dtype=bool) for name in
               ("endpoint_outside", "endpoint_inside_crossed_bucket", "endpoint_inside_same_bucket")}

    for start, end in zip(starts, np.r_[starts[1:], len(prices) - 1], strict=True):
        span = slice(start, end)
        path = prices[start:end + 1]
        bins = marks.buckets[start] + np.arange(-tau, tau + 1)
        low, high = WIDTH * bins, WIDTH * (bins + 1)
        x, y = marks.amounts(start, end + 1, bins)
        values = x * path[:, None] + y
        p0, p1 = path[:-1, None], path[1:, None]
        open_gas = 430_000 * 20e-9 * n_bins * path[0]
        close_gas = 215_000 * 20e-9 * n_bins * path[-1]
        held = settle_fixed(path, bins, x, y, values, weight, capital - open_gas)
        capital = float(values[-1] @ held - close_gas)
        gas_total += open_gas + close_gas

        pool_values = pool_bucket_values(p0, p1, bins, mu[span], var[span], grid)
        historical = pool_values / values[:-1]
        per_unit_fee = FEE * (p1 * np.maximum(np.diff(x, axis=0), 0) + np.maximum(np.diff(y, axis=0), 0))
        model_pool_fee = per_unit_fee * historical
        diluted = held / (historical + held)
        active = (p1 > low) & (p1 < high)
        allowed = (mu[span] != MISSING) & (mu[span] != -3)

        fees["fixed_liquidity"][span] = np.where(allowed, (per_unit_fee * np.minimum(held, historical)).sum(axis=1), 0)
        diluted_fees = np.where(allowed, (model_pool_fee * diluted).sum(axis=1), 0)
        fees["diluted_share"][span] = diluted_fees
        # Normalize across the full path, including any bins outside the LP's ladder.
        scale = np.divide(observed[span], modeled[span], out=np.zeros(end - start), where=allowed)
        fees["observed_volume_on_path"][span] = diluted_fees * scale
        fees["observed_volume_at_endpoint"][span] = np.where(
            allowed, observed[span] * (active * diluted).sum(axis=1), 0,
        )

        ends_inside = active.any(axis=1)
        crossed = marks.buckets[start + 1:end + 1] != marks.buckets[start:end]
        regions["endpoint_outside"][span] = ~ends_inside
        regions["endpoint_inside_crossed_bucket"][span] = ends_inside & crossed
        regions["endpoint_inside_same_bucket"][span] = ends_inside & ~crossed
    delta = fees["observed_volume_at_endpoint"] - fees["observed_volume_on_path"]
    return {
        "working_capital": capital, "gas": float(gas_total),
        "fees": {key: float(arr.sum()) for key, arr in fees.items()},
        "endpoint_effect_by_region": {
            key: {
                "delta_usdc": float(delta[mask].sum()),
                "affected_swaps": int(np.count_nonzero(np.abs(delta[mask]) > 1e-8)),
            }
            for key, mask in regions.items()
        },
    }


def compare(prices, marks, reference, tau, mu, var, grid, observed, modeled):
    starts = epoch_starts(marks.buckets, 0, tau=tau)
    np.testing.assert_array_equal(starts, reference["entry_swap_indices"])
    result = fixed_liquidity_fees(prices, marks, starts, tau, mu, var, grid, observed, modeled)
    for key, name in (("fixed_liquidity", "fixed_liquidity_paper_fees"),
                      ("observed_volume_at_endpoint", "fixed_liquidity_fractal_fees")):
        np.testing.assert_allclose(result["fees"][key], reference[name]["lp_fees"], atol=0.005, rtol=0)
        np.testing.assert_allclose(result["working_capital"], reference[name]["working_capital"], atol=0.005, rtol=0)
    np.testing.assert_allclose(result["gas"], reference["gas"], atol=0.005, rtol=0)
    result["fees"].update(
        author_export=reference["author_export"]["lp_fees"],
        mark_every_swap=reference["full_mark_paper_fees"]["lp_fees"],
    )
    bridge = []
    for step in STEPS:
        total = result["fees"][step]
        bridge.append({"step": step, "lp_fees": total, "change": total - bridge[-1]["lp_fees"] if bridge else None})
    result["bridge"] = bridge
    result["epochs"] = len(starts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    parser.add_argument("--reference", type=Path, default=RESULTS / "table2_uniform.json")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    folder = args.authors_checkout / "USDC_ETH_005/tau_5"
    reference = read_json(args.reference)
    frame, _, prices, mu, var, _ = load_september_inputs(folder, args.author_swaps)
    mu, var = mu[1:], var[1:]
    (modeled,) = sheet_columns(folder / CACHE_FIT, "Sheet1", [1])
    modeled = modeled[1:]
    observed = frame.amount0.abs().to_numpy()[1:] * FEE
    grid, marks = profiles(), FractalMarks(prices)
    allowed = (mu != MISSING) & (mu != -3)
    reconstructed = total_model_fees(prices, marks.buckets, mu, var, grid, allowed)
    np.testing.assert_allclose(reconstructed[allowed], modeled[allowed], atol=1e-7, rtol=1e-8)
    if np.any(modeled[allowed] <= 0):
        raise ArithmeticError("An eligible swap is missing positive fitted fees for path normalization")

    results = {
        tau: compare(prices, marks, reference["scenarios"][str(tau)], tau, mu, var, grid, observed, modeled)
        for tau in (2, 5, 10)
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "table2_fee_attribution.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tau", "step", "lp_fees_usdc", "change_usdc"))
        for tau, result in results.items():
            for row in result["bridge"]:
                writer.writerow((tau, row["step"], row["lp_fees"], row["change"]))
            print(tau, result["bridge"], flush=True)
    store_json(args.out / "table2_fee_attribution.json", {
        "author_commit": SOURCE_COMMIT, "input_sha256": INPUT_FILES, "fractal_defi": reference["fractal_defi"],
        "start": reference["start"], "end_exclusive": reference["end_exclusive"],
        "retained_swaps": len(prices), "reinvest": False, "fee_mode": "aggregate",
        "max_abs_modeled_pool_fee_error": float(np.max(np.abs(reconstructed[allowed] - modeled[allowed]))),
        "scenarios": results,
    })


if __name__ == "__main__":
    main()
