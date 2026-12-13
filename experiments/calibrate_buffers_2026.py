"""Tune the price and time buffers independently, then run the last 30 UTC days."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path

from tau_reset.chain import DEFAULT_RPC, END, TEST, Rpc, read_json, store_json
from tau_reset.replay import assert_digest
from tau_reset.simulate import BUFFERS, DURATIONS, Headers, implementation_hashes, run, write_daily
from tau_reset.strategy import Rule, Settings


CALIBRATION_START = TEST  # 10 February 2026
HOLDOUT_START = "2026-11-10"
TAUS = (2, 5, 10, 20, 40)
GRIDS = {"price_buffer": BUFFERS, "timer": DURATIONS}
METRICS = (
    "terminal", "liquidated_terminal", "return", "mdd", "sharpe", "resets", "outside_fraction",
    "fees_usdc_at_swaps", "gas", "swap_fees", "slippage", "turnover", "inventory_pnl", "halted",
)


def get_headers(processed, online):
    rpc = Rpc(os.environ.get("TAU_ETH_RPC", DEFAULT_RPC)) if online else None
    return Headers(processed / "execution_headers.json", rpc)


def grid_for_tau(processed, verified, settings, tau, online):
    settings = replace(settings, tau=tau)
    variants = [("immediate", Rule("immediate"), settings)]
    variants.extend((f"{kind}_{value}", Rule(kind, value), settings)
                    for kind, values in GRIDS.items() for value in values if value)
    headers = get_headers(processed, online)
    results, _ = run(processed, verified, variants, CALIBRATION_START, HOLDOUT_START, headers, detailed=False)
    return [dict(strategy=kind, tau=tau, parameter=value, **{
        metric: results[(f"{kind}_{value}" if value else "immediate")][metric] for metric in METRICS
    }) for kind, values in GRIDS.items() for value in values], headers.used


def choose(rows):
    return max(rows, key=lambda row: (
        round(row["terminal"] * 100), -row["resets"], -row["tau"], -row["parameter"],
    ))


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calibrate(processed, out, verified, settings, metadata, workers, online):
    rows, used_headers = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(grid_for_tau, processed, verified, settings, tau, online): tau for tau in TAUS}
        for task in as_completed(tasks):
            batch, headers = task.result()
            rows.extend(batch)
            used_headers.update(headers)
            tau = tasks[task]
            print(f"Calibration complete for τ={tau}: {len(batch)} pairs", flush=True)
    rows.sort(key=lambda row: (row["strategy"], row["tau"], row["parameter"]))
    winners = {kind: choose(row for row in rows if row["strategy"] == kind) for kind in GRIDS}
    write_rows(out / "calibration.csv", rows)
    store_json(out / "calibration.json", {
        **metadata, "start": CALIBRATION_START, "end_exclusive": HOLDOUT_START,
        "tau_values": TAUS, "grids": GRIDS, "target": "terminal_marked_usdc",
        "tie_break": "Terminal at cent precision, then fewer resets, smaller tau and smaller buffer",
        "winners": winners, "results": rows, "extra_headers": used_headers,
    })
    for kind, row in winners.items():
        print(f"Frozen {kind}: τ={row['tau']}, buffer={row['parameter']}, "
              f"capital={row['terminal']:,.2f} USDC", flush=True)


def holdout(processed, out, verified, settings, metadata, online):
    calibration = out / "calibration.json"
    frozen = read_json(calibration)
    if any(frozen[key] != value for key, value in metadata.items()) or frozen["end_exclusive"] != HOLDOUT_START:
        raise ValueError("Calibration does not match the archive, model settings or holdout boundary")
    variants, immediate = [], {}
    for kind, row in frozen["winners"].items():
        configured = replace(settings, tau=row["tau"])
        variants.append((kind, Rule(kind, row["parameter"]), configured))
        immediate[row["tau"]] = configured
    variants.extend((f"immediate_tau_{tau}", Rule("immediate"), cfg) for tau, cfg in sorted(immediate.items()))
    variants.extend((name, Rule(kind), settings) for name, kind in (
        ("hold", "hold"), ("v2", "v2"), ("passive_v3", "passive"),
    ))
    headers = get_headers(processed, online)
    headers.rows.update(frozen["extra_headers"])
    results, portfolios = run(processed, verified, variants, HOLDOUT_START, END, headers)
    write_daily(out, portfolios)
    write_rows(out / "test.csv", [dict(
        strategy=name, tau=result["settings"]["tau"] if result["rule"]["kind"] not in ("hold", "v2") else None,
        parameter=result["rule"]["parameter"], **{metric: result[metric] for metric in METRICS},
    ) for name, result in results.items()])
    store_json(out / "test.json", {
        **metadata, "start": HOLDOUT_START, "end_exclusive": END,
        "calibration_sha256": sha256(calibration.read_bytes()).hexdigest(),
        "timer_minus_price_buffer": results["timer"]["terminal"] - results["price_buffer"]["terminal"],
        "metrics": results, "extra_headers": headers.used,
    })
    for name, row in results.items():
        print(f"Holdout {name}: {row['terminal']:,.2f} USDC", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "test", "all"), default="all", nargs="?")
    parser.add_argument("--processed", type=Path, default=Path("data/processed/ethereum"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/buffers_2026"))
    parser.add_argument("--workers", type=int, default=len(TAUS))
    parser.add_argument("--online", action="store_true", help="Retrieve missing execution block timestamps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    settings = Settings()
    metadata = {
        "raw_manifest_sha256": verified["raw_manifest_sha256"], "events_sha256": verified["events_sha256"],
        "fractal_defi": version("fractal-defi"), "settings": asdict(settings),
        "implementation": implementation_hashes(),
        "calibration_script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if args.stage in ("calibrate", "all"):
        calibrate(args.processed, args.out, verified, settings, metadata, args.workers, args.online)
    if args.stage in ("test", "all"):
        holdout(args.processed, args.out, verified, settings, metadata, args.online)


if __name__ == "__main__":
    main()
