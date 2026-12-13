"""Isolate inventory accounting switches on the authors' 2026 uniform eta=35 run."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from author_fee_model import (
    EPSILON, FEE, GAUSSIAN_RADIUS, INITIAL_WEALTH, MISSING, POOL_TVL, TAU, VARIANCES, WIDTH,
    amounts_per_liquidity, bucket, epochs, fit_pool, fitted_centers, profiles,
)
from run_author_2026 import END, START, archive_swaps
from tau_reset.chain import read_json, store_json

MODES = ("resize_skip", "resize_mark", "fixed_skip", "fixed_mark")
BUFFER = 35


def run(prices, means, variances):
    starts = epochs(prices, lower_buffer=BUFFER)
    ends = np.r_[starts[1:], len(prices) - 1]
    pool_profiles = profiles()
    bin_count = 2 * TAU + 1
    wealth = np.full(len(MODES), float(INITIAL_WEALTH))
    cumulative_fees = np.zeros(len(MODES))
    previous_fees = np.zeros(len(MODES))
    total_gas = 0.0
    for start, end in zip(starts, ends, strict=True):
        if start == end:
            continue
        wealth += previous_fees
        entry_gas = prices[start] * 430_000 * 20e-9 * bin_count
        close_gas = prices[end] * 215_000 * 20e-9 * bin_count
        total_gas += entry_gas + close_gas
        wealth -= entry_gas
        p0, p1 = prices[start:end, None], prices[start + 1:end + 1, None]
        bins = bucket(prices[start]) + np.arange(-TAU, TAU + 1)
        low = WIDTH * bins
        high = low + WIDTH
        x0, y0 = amounts_per_liquidity(p0, low, high)
        x1, y1 = amounts_per_liquidity(p1, low, high)
        value0, value1 = p0 * x0 + y0, p1 * x1 + y1
        factor = (value1 / value0).mean(axis=1)
        fee_per_liq = FEE * (p1 * np.maximum(x1 - x0, 0) + np.maximum(y1 - y0, 0))
        fee_per_dollar = fee_per_liq / value0
        mu, var = means[start:end], variances[start:end]
        valid = mu != MISSING
        allowed = valid & (mu != -3)
        offsets = bins - fitted_centers(p0, p1) + GAUSSIAN_RADIUS
        inside = (0 <= offsets) & (offsets <= 2 * GAUSSIAN_RADIUS)
        mi = np.rint((np.where(valid, mu, 0) + 3) * 2).astype(int)
        vi = np.rint(
            (np.where(valid, var, VARIANCES[0]) - VARIANCES[0]) / (VARIANCES[1] - VARIANCES[0])
        ).astype(int)
        pool_value = POOL_TVL * np.where(inside, pool_profiles[
            mi[:, None], np.clip(offsets, 0, 2 * GAUSSIAN_RADIUS), vi[:, None]
        ], EPSILON)
        fixed = wealth[2:, None] / (bin_count * value0[0])
        fixed_change = (value1 - value0) @ fixed.T
        fixed_fees = np.minimum(fixed, (pool_value/value0)[:, None, :]) @ fee_per_liq[:, :, None]
        fixed_fees = fixed_fees[:, :, 0]
        fixed_fees[~allowed] = 0
        previous_fees = np.zeros(len(MODES))
        for j in range(end - start):
            if allowed[j]:
                previous_fees[:2] += np.minimum(wealth[:2, None]/bin_count, pool_value[j]) @ fee_per_dollar[j]
            if valid[j]:
                wealth[0] *= factor[j]
            wealth[1] *= factor[j]
        wealth[2] += fixed_change[valid, 0].sum()
        wealth[3] += fixed_change[:, 1].sum()
        previous_fees[2:] = fixed_fees.sum(axis=0)
        wealth -= close_gas
        cumulative_fees += previous_fees
    totals = wealth + previous_fees
    return {
        "resets": len(starts) - 1, "input_swaps": len(prices),
        "scenarios": {name: {
            "terminal": float(totals[i]), "fees": float(cumulative_fees[i]), "gas": float(total_gas),
            "inventory_pnl": float(totals[i] - INITIAL_WEALTH - cumulative_fees[i] + total_gas),
        } for i, name in enumerate(MODES)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/ethereum"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/author_port"))
    parser.add_argument("--reference", type=Path, default=Path("experiments/results/author_port/table4_buffers.json"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/author_port/buffer_accounting.json"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    _, prices, volume, _, source = archive_swaps(args.archive, args.cache / "swaps_2026.npz")
    reference = read_json(args.reference)
    if reference["ethereum_manifest_sha256"] != source:
        raise ValueError("Reference and diagnostic use different archives")
    mu, var, _ = fit_pool(prices, volume)
    result = run(prices, mu, var)
    combined = reference["2026"]["35"]["portfolios"]["uniform"]
    for field, key in (("terminal", "total"), ("fees", "fees"), ("gas", "gas")):
        np.testing.assert_allclose(result["scenarios"]["resize_skip"][field], combined[key], rtol=0, atol=0.005)
    result.update({
        "start": START, "end_exclusive": END, "ethereum_manifest_sha256": source,
        "reference_sha256": sha256(args.reference.read_bytes()).hexdigest(),
        "prices": "Author-cleaned transaction prices", "lower_buffer": BUFFER,
        "weights": "uniform", "reinvest": True,
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.out, result)
    print(result["scenarios"])


if __name__ == "__main__":
    main()
