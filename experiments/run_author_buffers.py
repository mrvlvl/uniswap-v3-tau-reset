"""Cross-check the lower-buffer variants of Table 4 with the authors' frozen model."""

import argparse
from pathlib import Path

import numpy as np

from author_fee_model import PORTFOLIOS, epochs, evaluate, fit_pool
from run_author_2026 import (
    CACHE_FIT, END, EXPORT, START, allocations, archive_swaps, store_json, summarize,
)
from tau_reset.replay import assert_digest
from verify_paper_baseline import INPUT_FILES, september_swaps, sheet_columns

PUBLISHED = {20: {"epochs": 9, "terminal": 1_054_400}, 35: {"epochs": 4, "terminal": 1_093_400}}


def evaluate_buffer(folder, cex, time, prices, volume, mu, var, parameter, control):
    starts = epochs(prices, lower_buffer=parameter)
    weights, future = allocations(folder, cex, time[starts], control)
    principal, fees, gas = evaluate(prices, volume, starts, weights, mu, var, reinvest=True)
    summary = summarize(prices, volume, starts, principal, fees, gas, mu, time)
    last_entry = starts[starts < len(prices) - 1][-1]
    reinvested = fees[:last_entry].sum(axis=0)
    for name, amount in zip(PORTFOLIOS, reinvested, strict=True):
        portfolio = summary["portfolios"][name]
        portfolio["reinvested_fees"] = float(amount)
        portfolio["total"] -= float(amount)
    summary["selection_future_minute_epochs"] = future
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    parser.add_argument("--cex", type=Path, default=Path("data/raw/author_port"))
    parser.add_argument("--archive", type=Path, default=Path("data/raw/ethereum"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/author_port"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/author_port"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.authors_checkout / "USDC_ETH_005/tau_5"
    assert_digest(args.author_swaps, INPUT_FILES["swaps"])
    assert_digest(folder / EXPORT, INPUT_FILES["export"])
    assert_digest(folder / CACHE_FIT, INPUT_FILES["fits"])
    frame, _ = september_swaps(args.author_swaps)
    old_time = frame.index.to_numpy()
    (old_price,) = sheet_columns(folder / EXPORT, "Sheet1", ["Price"])
    old_vol = frame.amount0.abs().to_numpy()
    historical, _, old_mu, old_var = sheet_columns(folder / CACHE_FIT, "Sheet1", [0, 1, 2, 3])
    np.testing.assert_allclose(old_vol[1:] * 0.0005, historical[1:], rtol=1e-9, atol=1e-10)
    results = {"publication_table_4": PUBLISHED, "september_2024": {}, "2026": {},
               "start": START, "end_exclusive": END}
    for parameter, known in PUBLISHED.items():
        control = evaluate_buffer(folder, args.cex, old_time, old_price, old_vol,
                                  old_mu[1:], old_var[1:], parameter, True)
        if round(control["portfolios"]["ensemble"]["total"], -2) != known["terminal"]:
            raise ValueError(f"September ensemble does not reproduce Table 4 for η={parameter}")
        if control["epochs"] != known["epochs"]:
            raise ValueError(f"Unexpected epoch count for η={parameter}")
        results["september_2024"][parameter] = control
        print("September", parameter, control["portfolios"]["ensemble"], flush=True)
    time, price, volume, _, source = archive_swaps(args.archive, args.cache / "swaps_2026.npz")
    mu, var, _ = fit_pool(price, volume)
    for parameter in PUBLISHED:
        run = evaluate_buffer(folder, args.cex, time, price, volume, mu, var, parameter, False)
        results["2026"][parameter] = run
        print("2026", parameter, run["portfolios"]["ensemble"], flush=True)
    results["ethereum_manifest_sha256"] = source
    store_json(args.out / "table4_buffers.json", results)


if __name__ == "__main__":
    main()
