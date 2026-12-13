"""Reproduce the uniform WETH/USDC 0.05% results of Urusov et al. Table 2."""

import argparse
import csv
from importlib.metadata import version
from pathlib import Path

import numpy as np

from author_fee_model import profiles
from fractal.core.base import Action
from reproduce_urusov_tables import (
    FractalMarks, builtin_observations, load_september_inputs, mint_ladder,
    notebook_export_gas, run,
)
from tau_reset.chain import store_json
from tau_reset.replay import assert_digest
from tau_reset.strategy import Ladder
from verify_paper_baseline import (
    CSV_PRICE_RTOL, FEE, INITIAL_WEALTH, INPUT_FILES, SOURCE_COMMIT, WIDTH, epoch_starts, sheet_columns,
)


# Epoch count, LP fees and exported gas from the first (uniform) figures.
PUBLISHED = {2: (241, 204_800, 37_400), 5: (55, 113_400, 18_700), 10: (16, 65_200, 10_500)}
EXPORT_DIGESTS = {
    2: "035963252ddeb2a8c803db17ba6c757cece7faaf0122181612074e714503e848",
    5: INPUT_FILES["export"],
    10: "a54a7ba5aafe4baec9f73cbfe6ea6d4aa547ba6c58af260332c01e3ffaec2c4c",
}
SCENARIOS = ("paper_rules", "full_mark_paper_fees", "fixed_liquidity_paper_fees", "fixed_liquidity_fractal_fees")


def native_fees(prices, marks, observations, starts, tau, weight):
    """Keep Fractal's fee cash separate from the capital used to open the next ladder."""
    capital, earned = INITIAL_WEALTH, 0.0
    for start, end in zip(starts, np.r_[starts[1:], len(prices) - 1], strict=True):
        bins = marks.buckets[start] + np.arange(-tau, tau + 1)
        x, y = (amount[0] for amount in marks.amounts(start, start + 1, bins))
        open_gas = 430_000 * 20e-9 * len(bins) * prices[start]
        close_gas = 215_000 * 20e-9 * len(bins) * prices[end]
        entities = mint_ladder(
            prices[start], bins, x, y, prices[start] * x + y, weight, capital - open_gas, fee_model="aggregate",
        )
        for i in range(start + 1, end + 1):
            slot = marks.buckets[i] - bins[0]
            if 0 <= slot < len(entities):
                # Only one position can be active. Fractal applies the boundary and fee checks.
                entities[slot].update_state(observations[i].states["UNISWAP_V3"])
        capital = -close_gas
        final_state = Ladder.state(prices[end])
        for entity in entities:
            entity.update_state(final_state)
            earned += entity.internal_state.cash
            entity.execute(Action("burn_pair", {}))
            usdc, weth = entity.burned
            capital += usdc + weth * prices[end]
    return {"working_capital": float(capital), "lp_fees": float(earned), "capital_including_fees": float(capital + earned)}


def compare(prices, observations, marks, means, variances, grid, tau, export):
    starts = epoch_starts(marks.buckets, 0, tau=tau)
    weight = np.full(2 * tau + 1, 1 / (2 * tau + 1))
    equity, principal, fees, gas, _ = run(
        prices, marks, starts, np.tile(weight, (len(starts), 1)), tau, means, variances, grid, reinvest=False,
    )
    results = {
        kind: {"working_capital": float(principal[i, -1]), "lp_fees": float(fees[i].sum()),
               "capital_including_fees": float(equity[i, -1])}
        for i, kind in enumerate(SCENARIOS[:-1])
    }
    results[SCENARIOS[-1]] = native_fees(prices, marks, observations, starts, tau, weight)
    np.testing.assert_allclose(
        results[SCENARIOS[-1]]["working_capital"], results[SCENARIOS[-2]]["working_capital"], atol=1e-5, rtol=0,
    )
    epochs_published, fees_published, gas_published = PUBLISHED[tau]
    exported_gas = float(gas.sum()) - notebook_export_gas(prices, starts, tau)
    if len(starts) != epochs_published or round(results["paper_rules"]["lp_fees"], -2) != fees_published:
        raise ArithmeticError(f"Uniform results for tau={tau} disagree with Table 2")
    if round(exported_gas, -2) != gas_published:
        raise ArithmeticError(f"Published gas for tau={tau} disagrees with the re-created export")
    assert_digest(export, EXPORT_DIGESTS[tau])
    ref_prices, ref_principal, ref_fees, ref_gas = sheet_columns(
        export, "Sheet1", ["Price", "W_LP flt", "flat", "Costs LP"],
    )
    np.testing.assert_allclose(prices, ref_prices, atol=0, rtol=CSV_PRICE_RTOL)
    np.testing.assert_allclose(principal[0], ref_principal, atol=0.005, rtol=0)
    np.testing.assert_allclose(fees[0], ref_fees, atol=0.005, rtol=0)
    np.testing.assert_allclose(exported_gas, ref_gas.sum(), atol=0.005, rtol=0)
    ref_working_capital = float(ref_principal[-1])
    ref_earned_fees = float(ref_fees.sum())
    ref_final_capital = ref_working_capital + ref_earned_fees
    np.testing.assert_allclose(equity[0, -1], ref_final_capital, atol=0.005, rtol=0)
    return {
        "tau": tau, "epochs": len(starts), "entry_swap_indices": starts.tolist(),
        "gas": float(gas.sum()), "exported_gas": exported_gas,
        "publication": {"epochs": epochs_published, "lp_fees": fees_published, "gas": gas_published},
        "author_export": {
            "file": f"USDC_ETH_005/tau_{tau}/{export.name}", "sheet": "Sheet1", "sha256": EXPORT_DIGESTS[tau],
            "working_capital": ref_working_capital, "lp_fees": ref_earned_fees,
            "capital_including_fees": ref_final_capital,
            "max_abs_row_difference_capital": float(np.max(np.abs(principal[0] - ref_principal))),
            "max_abs_row_difference_fees": float(np.max(np.abs(fees[0] - ref_fees))),
        },
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    parser.add_argument("--out", type=Path, default=Path("experiments/results/urusov_tables"))
    args = parser.parse_args()
    pool = args.authors_checkout / "USDC_ETH_005"
    frame, _, prices, mu, var, _ = load_september_inputs(pool / "tau_5", args.author_swaps)
    mu, var = mu[1:], var[1:]
    grid, marks = profiles(), FractalMarks(prices)
    observations = builtin_observations(prices, frame.amount0.abs().to_numpy(), frame.index.to_numpy(), mu, var, grid)
    results = {}
    for tau in PUBLISHED:
        export = pool / f"tau_{tau}" / f"p2_OOT_ARRAY_ELASTIC_100_final_noRET_FEES_c3t{tau}.xlsx"
        row = compare(prices, observations, marks, mu, var, grid, tau, export)
        results[tau] = row
        reference = row["author_export"]["capital_including_fees"]
        fractal = row["fixed_liquidity_fractal_fees"]["capital_including_fees"]
        print(f"tau={tau}, {row['epochs']} epochs, authors={reference:,.2f}, Fractal={fractal:,.2f} USDC", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "table2_uniform.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tau", "epochs", "author_export_working_capital", "author_export_lp_fees",
                         "author_export_capital_including_fees", *(f"{name}_capital_including_fees" for name in SCENARIOS),
                         "fractal_minus_author_export_capital", "published_lp_fees", "published_gas", "exported_gas", "gas",
                         *(f"{name}_lp_fees" for name in SCENARIOS)))
        for tau, row in results.items():
            ref = row["author_export"]
            balances = [row[name]["capital_including_fees"] for name in SCENARIOS]
            earnings = [row[name]["lp_fees"] for name in SCENARIOS]
            writer.writerow((tau, row["epochs"], ref["working_capital"], ref["lp_fees"],
                             ref["capital_including_fees"], *balances, balances[-1] - ref["capital_including_fees"],
                             row["publication"]["lp_fees"], row["publication"]["gas"], row["exported_gas"], row["gas"],
                             *earnings))
    store_json(args.out / "table2_uniform.json", {
        "author_commit": SOURCE_COMMIT, "input_sha256": INPUT_FILES, "fractal_defi": version("fractal-defi"),
        "start": "2024-09-01", "end_exclusive": "2024-10-01", "retained_swaps": len(prices),
        "pool": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640", "pool_fee": FEE, "bucket_width": WIDTH,
        "initial_capital": INITIAL_WEALTH, "lower_buffer": 0, "reinvest": False, "scenarios": results,
    })


if __name__ == "__main__":
    main()
