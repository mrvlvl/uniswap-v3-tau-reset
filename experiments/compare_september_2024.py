"""Run frozen Tau-Reset rules on September 2024, using both paper and archive inputs."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import groupby
import json
from math import ceil, sqrt
import os
from pathlib import Path

import numpy as np

from tau_reset.chain import DEFAULT_RPC, SWAP, Rpc, decode, order, read_json, signed, store_json, utc
from tau_reset.replay import Q96, assert_digest
from tau_reset.simulate import Headers, events, run, test_variants
from tau_reset.strategy import Rule, Settings
from verify_paper_baseline import CSV_PRICE_RTOL, FEE, INPUT_FILES, POOL_TVL, WIDTH, september_swaps, sheet_columns

START, END, WARMUP = "2024-09-01", "2024-10-01", "2024-08-24"
PAPER_CAPITAL = {
    "paper_buy_hold": 1_035_500, "paper_tau5": 809_800, "paper_tau40": 1_090_200,
    "paper_eta20": 1_054_400, "paper_eta35": 1_093_400,
}


def trade_key(tx, amount0, amount1):
    return tx, round(amount0, 6), round(amount1, 10)


def match_trades(raw, trades):
    """Tie authors' prices to their Ethereum blocks without reordering their CSV path."""
    manifest = read_json(raw / "manifest.json")
    lookup = defaultdict(list)
    start, end = utc(START), utc(END)
    for part in manifest["parts"]:
        path = raw / part["file"]
        assert_digest(path, part["sha256"])
        for log in read_json(path)["logs"]:
            if log["topics"][0] != SWAP:
                continue
            timestamp = int(log["blockTimestamp"], 16)
            if start <= timestamp < end:
                a0, a1, *_ = decode(log["data"])
                key = trade_key(log["transactionHash"], signed(a0) / 1e6, signed(a1) / 1e18)
                lookup[key].append((timestamp, order(log)))

    order_keys = []
    matches = ambiguous = 0
    by_timestamp = {timestamp: position[0] for entries in lookup.values() for timestamp, position in entries}
    for timestamp, amount0, amount1, tx, _ in trades.itertuples(name=None):
        options = [position for event_time, position in lookup.get(trade_key(tx, amount0, amount1), [])
                   if event_time == timestamp]
        if len(options) == 1:
            order_keys.append(options[0])
            matches += 1
        else:
            order_keys.append((by_timestamp[timestamp], -1, -1))
            ambiguous += int(len(options) > 1)

    block_ids = [position[0] for position in order_keys]
    if any(b < a for a, b in zip(block_ids, block_ids[1:])):
        raise ValueError("Author CSV does not progress in canonical block order")
    comparable = [(a, b) for a, b in zip(order_keys, order_keys[1:]) if min(a[1], b[1]) >= 0]
    return block_ids, {
        "matches_by_tx_amounts_timestamp": matches, "ambiguous_matches": ambiguous,
        "rows_matched_to_block": len(block_ids),
        "adjacent_order_inversions": sum(a > b for a, b in comparable),
    }


def raw_sqrt(p):
    return round(Q96 * 1e6 / sqrt(p))


def bucket(p):
    return ceil(p / WIDTH) - 1


@lru_cache(maxsize=2048)
def paper_profile(mean, variance):
    grid = np.linspace(-3, 3, 401)
    density = np.exp(-(grid - mean)**2 / (2 * variance))
    return POOL_TVL * density / density.sum()


def fitted_parts(p0, p1, mean, variance):
    """Rebuild the authors' fitted LP fee segments on the transaction-price path.

    The authors' Gaussian assigns a capital value to each $10 bin. Converting
    that value to fixed liquidity at p0 gives the historical leg of our fee-share
    equation. Price, fitted profile, and LRF all come from the author inputs.
    """
    token = int(p1 < p0)
    if p0 == p1 or mean in (1000, -3):
        return token, []
    if not variance > 0:
        raise ValueError("Non-positive fitted variance")
    profile = paper_profile(float(mean), float(variance))
    mid = bucket((p0 + p1) / 2)
    lo, hi = sorted((p0, p1))
    parts = []
    for j in range(max(bucket(lo), mid - 200), min(bucket(hi), mid + 200) + 1):
        a, b = j * WIDTH, (j + 1) * WIDTH
        low, high = max(a, lo), min(b, hi)
        if low >= high:
            continue
        z = sqrt(min(max(p0, a), b))
        unit_value = p0 * (1 / z - 1 / sqrt(b)) + z - sqrt(a)
        liquidity = float(profile[200 + j - mid]) / unit_value
        if not liquidity:
            continue
        a_raw, b_raw = raw_sqrt(low), raw_sqrt(high)
        if token == 0:
            gross = FEE * liquidity * (sqrt(high) - sqrt(low)) * 1e6
            parts.append([a_raw, b_raw, liquidity * 1e12, gross, 0])
        else:
            gross = FEE * liquidity * (1 / sqrt(low) - 1 / sqrt(high)) * 1e18
            parts.append([b_raw, a_raw, liquidity * 1e12, gross, 0])
    return token, parts


def paper_input(native, archive, paper_dir, swaps, audit):
    assert_digest(swaps, INPUT_FILES["swaps"])
    folder = paper_dir / "USDC_ETH_005/tau_5"
    fitted = folder / "p2_fast_OOT_ARRAY_ELASTIC_100.xlsx"
    exported = folder / "p2_OOT_ARRAY_ELASTIC_100_final_noRET_FEES_c3t5.xlsx"
    assert_digest(fitted, INPUT_FILES["fits"])
    assert_digest(exported, INPUT_FILES["export"])
    trades, raw_count = september_swaps(swaps, include_transaction=True)
    (prices,) = sheet_columns(exported, "Sheet1", ["Price"])
    times = trades.index.to_numpy()
    fact, _, means, variances = sheet_columns(fitted, "Sheet1", [0, 1, 2, 3])
    np.testing.assert_allclose(trades.price.to_numpy(), prices, rtol=CSV_PRICE_RTOL)
    np.testing.assert_allclose(trades.amount0.abs().to_numpy()[1:] * FEE, fact[1:], rtol=1e-9, atol=1e-10)
    if len(means) != len(prices):
        raise ValueError("Author swaps and author fitted profiles have different lengths")
    block_ids, relation = match_trades(archive, trades)
    out = audit / "authors"
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "events.jsonl.gz"
    stats = {
        **relation, "raw_csv_rows": raw_count, "retained_csv_rows": len(prices),
        "first_trade_price": float(prices[0]), "last_trade_price": float(prices[-1]),
        "raw_csv_sha256": INPUT_FILES["swaps"], "fitted_profiles_sha256": INPUT_FILES["fits"],
        "author_price_export_sha256": INPUT_FILES["export"],
        "author_first_trade_buy_hold_50_50": 5e5 * (1 + float(prices[-1] / prices[0])),
        "author_first_trade_buy_hold_100_weth": 1e6 * float(prices[-1] / prices[0]),
    }
    cursor = 0
    start = utc(START)
    with dest.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as encoded:
        def write(row):
            encoded.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")

        for block, available in groupby(events(native / "events.jsonl.gz"), key=lambda row: row[0]):
            rows = list(available)
            if rows[0][2] < start:
                for row in rows:
                    write(row)
                continue
            # Reuse the authors' order within a block because each fit belongs
            # to a specific pair in that sequence. V2 state is updated from Sync.
            for row in rows:
                if row[3] == "v2":
                    write(row)
            if cursor < len(prices) and block_ids[cursor] < block:
                raise ValueError("A retained author block is missing from native events")
            while cursor < len(prices) and block_ids[cursor] == block:
                token, parts = fitted_parts(prices[cursor - 1], prices[cursor],
                                           means[cursor], variances[cursor]) if cursor else (0, [])
                write([block, cursor, int(times[cursor]), "swap", raw_sqrt(prices[cursor]), 0, token, parts])
                cursor += 1
    if cursor != len(prices):
        raise ValueError("Did not write all retained September author swaps")
    stats["events_sha256"] = sha256(dest.read_bytes()).hexdigest()
    return out, stats


def comparison(out, results):
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "strategy", "terminal_usdc", "pnl_usdc", "resets",
                         "fees_usdc", "inventory_pnl_usdc", "gas_usdc", "swap_costs_usdc"))
        for source in ("archive", "authors"):
            for name, row in results[source]["metrics"].items():
                writer.writerow((source, name, row["terminal"], row["pnl"], row["resets"],
                                 row["fees_usdc_at_swaps"], row["inventory_pnl"], row["gas"],
                                 row["swap_fees"] + row["slippage"]))
            terminal = results[source]["buy_hold_100_weth"]
            writer.writerow((source, "buy_hold_100_weth", terminal, terminal - 1_000_000, 0, 0,
                             terminal - 1_000_000, 0, 0))
        for name, terminal in PAPER_CAPITAL.items():
            writer.writerow(("published", name, terminal, terminal - 1_000_000, None, None, None, None, None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("raw_p7_csv", type=Path)
    parser.add_argument("--archived", type=Path, default=Path("data/raw/september_2024"))
    parser.add_argument("--processed", type=Path, default=Path("data/processed/september_2024"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/september_2024"))
    parser.add_argument("--calibration", type=Path,
                        default=Path("experiments/results/ethereum/calibration.json"))
    parser.add_argument("--online", action="store_true", help="Download missing execution headers")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    frozen = read_json(args.calibration)
    settings = Settings(**frozen["settings"])
    variants = test_variants(frozen["winners"], settings)
    variants += [("price_buffer_20", Rule("price_buffer", 20), settings)]
    get_rpc = Rpc(os.environ.get("TAU_ETH_RPC", DEFAULT_RPC)) if args.online else None
    headers = Headers(args.processed / "execution_headers.json", get_rpc)
    results = {
        "start": START, "end_exclusive": END, "winners_from_2025_2026": frozen["winners"],
        "calibration_sha256": sha256(args.calibration.read_bytes()).hexdigest(),
        "archive": {"provenance": verified}, "published": PAPER_CAPITAL,
    }
    try:
        # The unchanged event model on a second period isolates the period change.
        for source in ("archive", "authors"):
            directory = args.processed
            if source == "authors":
                directory, provenance = paper_input(
                    args.processed, args.archived, args.authors_checkout, args.raw_p7_csv, args.processed
                )
                results["authors"] = {"provenance": provenance}
            scores, _ = run(directory, verified, variants, START, END, headers, warmup=WARMUP)
            results[source]["metrics"] = scores
            results[source]["buy_hold_100_weth"] = 2 * scores["hold"]["terminal"] - settings.capital
            print(source, {k: round(v["terminal"], 2) for k, v in scores.items()}, flush=True)
            store_json(args.out / "results.json", results)
        comparison(args.out, results)
    finally:
        headers.save()


if __name__ == "__main__":
    main()
