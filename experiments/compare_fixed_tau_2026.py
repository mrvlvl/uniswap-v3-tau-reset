"""Select both buffers at fixed tau, then compare with 100% WETH on the saved holdout."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from calibrate_buffers_2026 import GRIDS, METRICS, choose, get_headers, write_rows
from tau_reset.chain import UTC, read_json, store_json
from tau_reset.replay import assert_digest
from tau_reset.simulate import run
from tau_reset.strategy import Rule, Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/ethereum"))
    parser.add_argument("--results", type=Path, default=Path("experiments/results/buffers_2026"))
    parser.add_argument("--online", action="store_true", help="Retrieve missing execution block timestamps")
    args = parser.parse_args()
    out = args.results / "tau_5"
    out.mkdir(parents=True, exist_ok=True)

    source = args.results / "calibration.json"
    frozen = read_json(source)
    holdout = read_json(args.results / "test.json")
    verified = read_json(args.processed / "verified.json")
    parent_hash = holdout["calibration_sha256"]
    assert_digest(source, parent_hash)
    if verified["events_sha256"] != frozen["events_sha256"] or frozen["end_exclusive"] != holdout["start"]:
        raise ValueError("The replay or holdout does not match the saved grid")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])

    tau = 5
    settings = replace(Settings(**frozen["settings"]), tau=tau)
    rows = [row for row in frozen["results"] if row["tau"] == tau]
    winners = {}
    for kind, grid in GRIDS.items():
        candidates = [row for row in rows if row["strategy"] == kind]
        if sorted(row["parameter"] for row in candidates) != sorted(grid):
            raise ValueError(f"Incomplete calibration grid for {kind} at tau={tau}")
        winners[kind] = choose(candidates)
        winner = winners[kind]
        print(f"{kind} calibration: buffer={winner['parameter']}, {winner['terminal']:,.2f} USDC", flush=True)
    write_rows(out / "calibration.csv", rows)
    selected = out / "calibration.json"
    store_json(selected, {
        "source_calibration_sha256": parent_hash, "events_sha256": verified["events_sha256"],
        "start": frozen["start"], "end_exclusive": frozen["end_exclusive"],
        "settings": asdict(settings), "winners": winners,
    })

    variants = [(kind, Rule(kind, row["parameter"]), settings) for kind, row in winners.items()]
    variants.append(("hold_50_50", Rule("hold"), settings))
    headers = get_headers(args.processed, args.online)
    headers.rows.update(frozen["extra_headers"])
    headers.rows.update(holdout["extra_headers"])
    metrics, portfolios = run(args.processed, verified, variants, holdout["start"], holdout["end_exclusive"], headers)
    hold = metrics.pop("hold_50_50")
    capital = settings.capital
    weth_capital = 2 * hold["terminal"] - capital
    weth = 2 * hold["weth"]
    metrics["hold_weth"] = {
        "terminal": weth_capital, "pnl": weth_capital - capital, "return": weth_capital / capital - 1,
        "resets": 0, "fees_usdc_at_swaps": 0.0, "gas": 0.0, "swap_fees": 0.0, "slippage": 0.0,
        "open_price_usdc": capital / weth, "end_price_usdc": weth_capital / weth,
    }
    write_rows(out / "test.csv", [dict(
        strategy=name, tau=tau if name in winners else None,
        parameter=winners[name]["parameter"] if name in winners else None,
        **{metric: row.get(metric) for metric in METRICS},
    ) for name, row in metrics.items()])
    daily = []
    for portfolio in portfolios:
        is_hold = portfolio.name == "hold_50_50"
        for day, closing, *_ in portfolio.days:
            daily.append(dict(strategy="hold_weth" if is_hold else portfolio.name,
                              day=datetime.fromtimestamp(day, UTC).date().isoformat(),
                              capital=2 * closing - capital if is_hold else closing))
    write_rows(out / "daily.csv", daily)
    store_json(out / "test.json", {
        "source_calibration_sha256": parent_hash, "calibration_sha256": sha256(selected.read_bytes()).hexdigest(),
        "events_sha256": verified["events_sha256"], "fractal_defi": holdout["fractal_defi"],
        "start": holdout["start"], "end_exclusive": holdout["end_exclusive"], "settings": asdict(settings),
        "benchmark": "100% WETH valued at the common opening mark; no trades",
        "metrics": metrics, "extra_headers": headers.used,
    })
    for name, row in metrics.items():
        print(f"{name} holdout: {row['terminal']:,.2f} USDC, {row['resets']} resets", flush=True)


if __name__ == "__main__":
    main()
