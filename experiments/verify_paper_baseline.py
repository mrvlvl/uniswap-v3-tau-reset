"""Reconcile Urusov et al., September 2024, USDC/ETH 0.05%, uniform tau=5."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook


START = 1725148800  # 2024-09-01 00:00 UTC
END = 1727740800    # 2024-10-01 00:00 UTC
WIDTH, TAU, FEE = 10, 5, 0.0005
# The modern CSV float parser changes a few last digits for small WETH amounts.
CSV_PRICE_RTOL = 3e-8
POOL_TVL, INITIAL_WEALTH = 140_000_000, 1_000_000
SOURCE_COMMIT = "69a5b753cb5c36cdb3a71807e27172a3b03b0608"
INPUT_FILES = {
    "swaps": "cd997cb656ac642936584df7932089cd7db6f42129b38d7b788d044c25e5f048",
    "fits": "601a30da053cff7e5bd42fdd9c35b0d912af2755206a03467cedd3e293cd004b",
    "export": "54b28626aedd6f43af30ec00064fbd94d0f1c64e12ed3fbb43c3980432d52caf",
}


def september_swaps(path, *, include_transaction=False):
    columns = ["transaction.timestamp", "amount0", "amount1"]
    if include_transaction:
        columns.append("transaction.id")
    df = pd.read_csv(path, usecols=columns)
    df = df.set_index("transaction.timestamp")
    raw_count = int(((df.index >= START) & (df.index < END)).sum())
    # The authors' CSV reader rounded these five one- or two-wei swaps to
    # zero WETH. Preserve their retained timestamps with newer pandas parsers.
    dust = (df.amount0.abs() == 2e-6) & (df.amount1.abs() <= 2e-18)
    df = df.loc[(df.amount0 != 0) & (df.amount1 != 0) & ~dust].copy()
    df["price"] = (df.amount0 / df.amount1).abs()
    # Apply the notebook's filter in its original descending file order.
    while True:
        p = df.price.to_numpy()
        flags = np.flatnonzero(abs(1 - p[:-1] / p[1:]) > 0.05)
        df = df.loc[~df.index.isin(df.index[flags])]
        if len(flags) <= 10:
            break
    df = df.loc[(df.index >= START) & (df.index < END)].iloc[::-1]
    if not df.index.is_monotonic_increasing:
        raise ValueError("Swap timestamps are out of sequence")
    return df, raw_count


def sheet_columns(path, sheet, names):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book[sheet].values
        header = next(rows)
        indexes = [header.index(name) for name in names]
        data = np.array([[row[i] for i in indexes] for row in rows], dtype=float)
        return data.T
    finally:
        book.close()


def bucket(price):
    # digitize(right=True) on descending edges puts an exact edge in (a, b].
    return (np.ceil(price / WIDTH) - 1).astype(int)


def epoch_starts(buckets, lower_buffer, *, tau=TAU):
    starts = [0]
    center = buckets[0]
    for i, current in enumerate(buckets[1:], 1):
        if current > center + tau or current < center - tau - lower_buffer:
            starts.append(i)
            center = current
    return np.array(starts)


def amounts_per_liquidity(price, low, high):
    root = np.sqrt(np.clip(price, low, high))
    return 1 / root - 1 / np.sqrt(high), root - np.sqrt(low)


def replay_uniform(prices, starts, mu, variance):
    # The authors keep epoch bucket weights but resize liquidity on each pair.
    # Capture their convention here so discrepancies with held positions can be measured.
    n_bins = 2 * TAU + 1
    ends = np.r_[starts[1:], len(prices) - 1]
    centers = np.repeat(bucket(prices[starts]), ends - starts)
    low = WIDTH * (centers[:, None] + np.arange(-TAU, TAU + 1))
    high = low + WIDTH
    p0, p1 = prices[:-1, None], prices[1:, None]
    x0, y0 = amounts_per_liquidity(p0, low, high)
    x1, y1 = amounts_per_liquidity(p1, low, high)
    unit_value = p0 * x0 + y0
    gross_factor = np.mean((p1 * x1 + y1) / unit_value, axis=1)
    fee_per_dollar = FEE * (p1 * np.maximum(x1 - x0, 0) + np.maximum(y1 - y0, 0)) / unit_value

    # Saved fits describe the 401-bucket Gaussian around each pair's midpoint.
    # 1000 is the notebook's sentinel when no fit meets the OOT tolerance.
    valid = mu != 1000
    fee_allowed = valid & (mu != -3)
    profiles, profile_rows = np.unique(
        np.column_stack([mu, variance]), axis=0, return_inverse=True
    )
    weights = np.zeros((len(profiles), 401))
    grid = np.linspace(-3, 3, 401)
    for row, (mean, var) in enumerate(profiles):
        if mean != 1000:
            density = np.exp(-(grid - mean) ** 2 / (2 * var))
            weights[row] = density / density.sum()
    offsets = (low // WIDTH).astype(int) - bucket((p0 + p1) / 2)
    indexes = np.clip(200 + offsets, 0, 400)
    shares = np.where(abs(offsets) <= 200, weights[profile_rows[:, None], indexes], 0)
    pool_values = POOL_TVL * np.maximum(shares, 1e-60)

    gas_per_unit = 20e-9
    entry_costs = np.zeros(len(p0))
    exit_costs = np.zeros(len(p0))
    entry_costs[starts] = 430_000 * gas_per_unit * n_bins * prices[starts]
    exit_costs[ends - 1] = 215_000 * gas_per_unit * n_bins * prices[ends]
    wealth = INITIAL_WEALTH
    principal = np.empty(len(p0))
    fees = np.zeros(len(p0))
    for i in range(len(p0)):
        wealth -= entry_costs[i]
        if valid[i]:
            if fee_allowed[i]:
                capped = np.minimum(wealth / n_bins, pool_values[i])
                fees[i] = capped @ fee_per_dollar[i]
            wealth *= gross_factor[i]
        wealth -= exit_costs[i]
        principal[i] = wealth
    # In a one-transition epoch the notebook writes exit gas over entry gas
    # in the exported column, while deducting both amounts from principal.
    reported_gas = np.where(exit_costs > 0, exit_costs, entry_costs)
    return principal, fees, entry_costs + exit_costs, reported_gas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("raw_p7_csv", type=Path)
    args = parser.parse_args()
    folder = args.authors_checkout / "USDC_ETH_005/tau_5"
    fits = folder / "p2_fast_OOT_ARRAY_ELASTIC_100.xlsx"
    export = folder / "p2_OOT_ARRAY_ELASTIC_100_final_noRET_FEES_c3t5.xlsx"
    for key, path in (("swaps", args.raw_p7_csv), ("fits", fits), ("export", export)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != INPUT_FILES[key]:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")

    df, raw_count = september_swaps(args.raw_p7_csv)
    prices = df.price.to_numpy()
    prices_xl, wealth_xl, flat_xl, ensemble_xl, gas_xl, pool_xl = sheet_columns(
        export, "Sheet1", ["Price", "W_LP flt", "flat", "Inter", "Costs LP", "MRts_P"]
    )
    fact, fitted, mu, variance = sheet_columns(fits, "Sheet1", [0, 1, 2, 3])
    np.testing.assert_allclose(prices, prices_xl, rtol=CSV_PRICE_RTOL)
    prices = prices_xl
    fact_raw = df.amount0.abs().to_numpy()[1:] * FEE
    np.testing.assert_allclose(fact[1:], fact_raw, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(fitted, pool_xl, rtol=1e-8, atol=1e-8)
    bins = bucket(prices)
    starts = epoch_starts(bins, 0)
    principal, fees, gas, reported_gas = replay_uniform(prices, starts, mu[1:], variance[1:])
    np.testing.assert_allclose(principal, wealth_xl[1:], rtol=1e-8, atol=0.01)
    np.testing.assert_allclose(fees, flat_xl[1:], rtol=1e-8, atol=0.01)
    np.testing.assert_allclose(reported_gas, gas_xl[1:], atol=1e-7)
    epoch_counts = {eta: len(epoch_starts(bins, eta)) for eta in range(0, 41, 5)}
    if list(epoch_counts.values()) != [55, 31, 21, 13, 9, 11, 11, 4, 4]:
        raise ValueError("Epoch counts differ from paper Table 4")
    print(json.dumps({
        "commit": SOURCE_COMMIT, "sha256": INPUT_FILES,
        "pool": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640",
        "period_utc": ["2024-09-01", "2024-10-01 (exclusive)"],
        "raw_swaps": raw_count, "retained_prices": len(prices), "transitions": len(fees),
        "missing_fits": int(sum(mu[1:] == 1000)), "lrf_zero_fee": int(sum(mu[1:] == -3)),
        "epochs_by_eta_down": epoch_counts,
        "pool_fee_from_raw_usdc": round(float(fact_raw.sum()), 2),
        "pool_fee_from_saved_fit_usdc": round(float(fitted.sum()), 2),
        "replayed_uniform_lp_fees_usdc": round(float(fees.sum()), 2),
        "replayed_uniform_principal_usdc": round(float(principal[-1]), 2),
        "replayed_gas_usdc": round(float(gas.sum()), 2),
        "exported_gas_usdc": round(float(reported_gas.sum()), 2),
        "exported_ensemble_lp_fees_usdc": round(float(ensemble_xl.sum()), 2),
        "max_abs_row_difference_usdc": {
            "uniform_principal": float(max(abs(principal - wealth_xl[1:]))),
            "uniform_fees": float(max(abs(fees - flat_xl[1:]))),
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
