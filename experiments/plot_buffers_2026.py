"""Plot the frozen buffer strategies and benchmarks on the 30-day holdout."""

import argparse
from pathlib import Path

from tau_reset.chain import read_json
from tau_reset.reporting import daily_data, equity_figure, risks_and_costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("experiments/results/buffers_2026"))
    args = parser.parse_args()
    result = read_json(args.out / "test.json")
    daily = daily_data(args.out, result)
    tau = result["metrics"]["timer"]["settings"]["tau"]
    immediate = f"immediate_tau_{tau}"
    series = {key: daily[key] for key in ("timer", "price_buffer", "hold", "v2", "passive_v3")}
    series["immediate"] = daily[immediate]
    result["metrics"]["immediate"] = result["metrics"][immediate]
    equity_figure(args.out, result, series)
    risks_and_costs(args.out, result, series)


if __name__ == "__main__":
    main()
