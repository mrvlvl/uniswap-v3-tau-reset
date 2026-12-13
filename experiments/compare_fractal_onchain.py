"""Compare stock Fractal's September 2024 swap backtest with Urusov's uniform Table 2."""

import argparse
import csv
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fractal.core.base import Observation
from fractal.core.entities import UniswapV3LPGlobalState
from fractal.loaders.onchain import UniswapV3SwapsLoader
from fractal.strategies.tau_reset_strategy import TauResetStrategy

from compare_uniform_table2 import PUBLISHED
from reproduce_urusov_tables import compare_builtin, run_builtin_tau_reset, tau_for_width
from tau_reset.chain import V3, read_json, store_json
from tau_reset.replay import SPACING, assert_digest
from verify_paper_baseline import FEE, INITIAL_WEALTH, SOURCE_COMMIT, WIDTH


START = "2024-09-01"
END = "2024-10-01"
UNIFORM_EXPORT = Path(__file__).parent / "results/urusov_tables/table2_uniform.json"


class ArchivedSwapTransport:
    """Serve the raw JSON-RPC records for the two calls used by Fractal's loader."""

    def __init__(self, raw):
        self.raw = raw
        self.manifest = read_json(raw / "manifest.json")
        bounds_file = raw / "boundaries.json"
        assert_digest(bounds_file, self.manifest["metadata"][bounds_file.name])
        self.bounds = read_json(bounds_file)
        if (self.bounds["chain"], self.bounds["v3"]) != (1, V3):
            raise ValueError(f"Expected the Ethereum WETH/USDC 0.05% pool in {bounds_file}")
        self.first = self.bounds["limits"][START]["first"]
        self.last = self.bounds["limits"][END]["previous"]
        self.headers = {header["block"]: header for header in (self.first, self.last)}

    def post(self, url, json):
        method, params = json["method"], json["params"]
        if method == "eth_getBlockByNumber":
            header = self.headers[int(params[0], 16)]
            result = {"timestamp": hex(header["timestamp"])}
        elif method == "eth_getLogs":
            result = self.logs(params[0])
        else:
            raise ValueError(f"Unexpected loader RPC method {method}")
        return {"jsonrpc": "2.0", "id": json["id"], "result": result}

    def logs(self, query):
        left, right = int(query["fromBlock"], 16), int(query["toBlock"], 16)
        if query["address"].lower() != V3 or query["topics"] != [UniswapV3SwapsLoader.SWAP_TOPIC]:
            raise ValueError("Expected the pool's Swap topic")
        next_block, logs = left, []
        for part in self.manifest["parts"]:
            part_left, part_right = max(left, part["left"]), min(right, part["right"])
            if part_left > part_right:
                continue
            if part_left != next_block:
                raise ValueError(f"Archive coverage gap or overlap at block {next_block}")
            path = self.raw / part["file"]
            assert_digest(path, part["sha256"])
            page = read_json(path)
            if (page["left"], page["right"], len(page["logs"])) != (part["left"], part["right"], part["count"]):
                raise ValueError(f"Archive chunk differs from its manifest: {path.name}")
            logs.extend(log for log in page["logs"] if log["address"].lower() == V3
                        and log["topics"][0] == UniswapV3SwapsLoader.SWAP_TOPIC
                        and part_left <= int(log["blockNumber"], 16) <= part_right)
            next_block = part_right + 1
        if next_block != right + 1:
            raise ValueError(f"Archive coverage stops at block {next_block - 1}, expected {right}")
        self.raw_swaps = logs
        return logs


def load_swaps(raw):
    archive = ArchivedSwapTransport(raw)
    first, last = archive.first["block"], archive.last["block"]
    loader = UniswapV3SwapsLoader(
        rpc_url="http://archive.local", pool=V3, token0_decimals=6, token1_decimals=18,
        start_block=first, end_block=last, chunk_size=last - first + 1, http=archive,
    )
    swaps = loader.read(with_run=True)

    keys, timestamps, liquidity = [], [], []
    for log in archive.raw_swaps:
        keys.append((int(log["blockNumber"], 16), int(log["logIndex"], 16)))
        timestamps.append(int(log["blockTimestamp"], 16))
        liquidity.append(int(log["data"][2 + 3 * 64:2 + 4 * 64], 16))
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Empty archive or duplicate swaps")
    keys = np.asarray(keys)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    np.testing.assert_array_equal(swaps[["block", "log_index"]].to_numpy(), keys[order])
    np.testing.assert_array_equal(swaps.liquidity.to_numpy(), np.asarray(liquidity, dtype=float)[order])
    return swaps, np.asarray(timestamps)[order], {
        "author_commit": SOURCE_COMMIT,
        "source": archive.bounds["source"],
        "publication": "https://arxiv.org/html/2505.15338v2",
        "pool": V3,
        "loader": "fractal.loaders.onchain.UniswapV3SwapsLoader",
        "raw_manifest_sha256": sha256((raw / "manifest.json").read_bytes()).hexdigest(),
        "first_block": first, "last_block": last,
        "price": "Inverse of the native loader's post-swap price, in USDC per WETH",
        "liquidity": "Active pool L from each raw Swap event, in contract units",
        "fee_model": "Aggregate, using the supplied post-swap price and active L",
        "pool_fee_estimate": "Positive input amount times 0.05%, valued at the post-swap price",
        "timestamps": "Actual block timestamps from the archived logs",
        "swap_filter": "All Swap events in the period, in (block, log_index) order",
    }


def compare_uniform(out, prices, observations, day_ends, input_details):
    author_exports = read_json(UNIFORM_EXPORT)["scenarios"]
    results, rows = {}, []
    for tau_paper, (epochs_paper, fees_paper, gas_paper) in PUBLISHED.items():
        bins = 2 * tau_paper + 1
        width = bins * WIDTH
        tau_fractal = tau_for_width(width, prices[0])
        run = run_builtin_tau_reset(
            tau_fractal, observations, day_ends, gas_positions=bins, swap_fee_rate=0.0,
            close_at_end=True, reinvest_fees=False,
        )
        author = author_exports[str(tau_paper)]["author_export"]
        author_capital = author["capital_including_fees"]
        row = {
            "tau_paper": tau_paper, "tau_fractal": tau_fractal, "initial_width_usdc": width,
            "publication_lp_fees": fees_paper, "fractal_lp_fees": run["earned_fees"],
            "fractal_minus_publication_lp_fees": run["earned_fees"] - fees_paper,
            "publication_epochs": epochs_paper, "fractal_epochs": run["epochs"],
            "publication_gas": gas_paper, "fractal_gas": run["gas"],
            "author_export_capital_including_fees": author_capital,
            "fractal_capital_including_fees": run["terminal"],
            "fractal_minus_author_export_capital": run["terminal"] - author_capital,
        }
        rows.append(row)
        results[str(tau_paper)] = {**row, "fractal": run, "author_export": author}
        print(f"Table 2, tau={tau_paper}: {run['earned_fees']:.2f} USDC fees, "
              f"{run['terminal']:.2f} USDC capital, {run['epochs']} epochs", flush=True)

    with (out / "table2_builtin.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    store_json(out / "table2_builtin.json", {
        **input_details, "start": START, "end_exclusive": END, "swaps": len(prices),
        "fractal_defi": version("fractal-defi"),
        "strategy": f"{TauResetStrategy.__module__}.{TauResetStrategy.__qualname__}",
        "initial_price": float(prices[0]), "initial_capital": INITIAL_WEALTH,
        "pool_fee_rate": FEE, "own_swap_fee_rate": 0.0, "tick_spacing": SPACING,
        "lower_buffer": 0, "reinvest_fees": False,
        "fee_accounting": "Keep each accrued LP fee in a USDC reserve outside the operating capital",
        "range_match": "Match initial width to the uniform paper portfolio's full width",
        "gas_gwei": 20, "gas_units_per_paper_bucket": {"open": 430_000, "close": 215_000},
        "final_position_closed": True, "runs": results,
    })


def swap_observations(prices, timestamps, liquidity, inputs):
    return [
        Observation(datetime.fromtimestamp(int(time), UTC), {"UNISWAP_V3": UniswapV3LPGlobalState(
            price=float(price), volume=float(volume), fees=FEE * float(volume), liquidity=float(active),
        )})
        for time, price, volume, active in zip(timestamps, prices, inputs, liquidity, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/september_2024"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/fractal_onchain_september_2024"))
    parser.add_argument("--tables-3-4", action="store_true", help="Repeat the earlier Tables 3 and 4 comparison")
    args = parser.parse_args()
    # Use the stock loader's cache through its supported DATA_PATH setting.
    with TemporaryDirectory() as cache:
        os.environ["DATA_PATH"] = cache
        swaps, timestamps, input_details = load_swaps(args.raw)

    prices = 1 / swaps.price.to_numpy()
    inputs = swaps.amount0.clip(lower=0).to_numpy() + swaps.amount1.clip(lower=0).to_numpy() * prices
    observations = swap_observations(prices, timestamps, swaps.liquidity, inputs)
    days = timestamps // 86_400
    day_ends = np.r_[np.flatnonzero(np.diff(days)), len(prices) - 1]
    input_details.update({"last_price": float(prices[-1]), "estimated_pool_fees_usdc": float((FEE * inputs).sum())})
    print(f"Loaded {len(swaps):,} swaps for {len(day_ends)} UTC days", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.tables_3_4:
        compare_builtin(args.out, prices, observations, day_ends, input_details=input_details)
    else:
        compare_uniform(args.out, prices, observations, day_ends, input_details)


if __name__ == "__main__":
    main()
