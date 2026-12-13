"""Compare lower-only buffers on the holdout and on ten consecutive test windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, timedelta
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import median

from calibrate_buffers_2026 import CALIBRATION_START, HOLDOUT_START, METRICS, choose, get_headers, write_rows
from tau_reset.chain import END, START, read_json, store_json, utc
from tau_reset.replay import assert_digest
from tau_reset.simulate import BUFFERS, DURATIONS, events, implementation_hashes, run, write_daily
from tau_reset.strategy import Rule, Settings


GRIDS = {"price_buffer": BUFFERS, "down_timer": DURATIONS}
TRAIN_DAYS, TEST_DAYS = 60, 30


def previous_at_midnight(target, left, right, headers):
    # Equal block and slot distances prove every intervening 12-second slot was filled.
    if right[1] - left[1] == 12 * (right[0] - left[0]):
        steps = (target - 1 - left[1]) // 12
        return {"block": left[0] + steps, "timestamp": left[1] + steps * 12}
    while right[0] - left[0] > 1:
        block = (left[0] + right[0]) // 2
        timestamp = headers.fetch(block)["timestamp"]
        if timestamp < target:
            left = block, timestamp
        else:
            right = block, timestamp
    return {"block": left[0], "timestamp": left[1]}


def add_boundaries(processed, verified, dates, headers):
    missing = iter(sorted(set(dates) - verified["limits"].keys()))
    day = next(missing, None)
    if day is None:
        return
    left = None
    for block, _, timestamp, *_ in events(processed / "events.jsonl.gz"):
        if left is not None and block == left[0]:
            continue
        while day is not None and timestamp >= utc(day):
            right = block, timestamp
            previous = previous_at_midnight(utc(day), left, right, headers)
            verified["limits"][day] = {"previous": previous}
            day = next(missing, None)
        if day is None:
            return
        left = block, timestamp
    raise ValueError(f"Replay does not bracket the UTC boundary for {day}")


def windows():
    end = date.fromisoformat(END)
    first = date.fromisoformat(START) + timedelta(days=TRAIN_DAYS)
    count = (end - first).days // TEST_DAYS
    return [((start - timedelta(days=TRAIN_DAYS)).isoformat(), start.isoformat(), stop.isoformat())
            for i in range(count, 0, -1)
            for start, stop in [(end - timedelta(days=i * TEST_DAYS),
                                 end - timedelta(days=(i - 1) * TEST_DAYS))]]


def strategy_name(kind, value):
    return f"{kind}_{value}" if value else "immediate"


def evaluate(processed, verified, settings, span, headers_cache, online, keep_daily=False):
    train_start, test_start, test_end = span
    headers = get_headers(processed, online)
    headers.rows.update(headers_cache)
    grid = [("immediate", Rule("immediate"), settings)]
    grid.extend((strategy_name(kind, value), Rule(kind, value), settings)
                for kind, values in GRIDS.items() for value in values if value)
    scores, _ = run(processed, verified, grid, train_start, test_start, headers, detailed=False)
    calibration = [dict(strategy=kind, tau=settings.tau, parameter=value, **{
        metric: scores[strategy_name(kind, value)][metric] for metric in METRICS
    }) for kind, values in GRIDS.items() for value in values]
    winners = {kind: choose([row for row in calibration if row["strategy"] == kind]) for kind in GRIDS}
    variants = [(kind, Rule(kind, row["parameter"]), settings) for kind, row in winners.items()]
    variants.extend((name, Rule(kind), settings) for name, kind in (
        ("immediate", "immediate"), ("hold", "hold"), ("v2", "v2"), ("passive_v3", "passive"),
    ))
    metrics, portfolios = run(processed, verified, variants, test_start, test_end, headers)
    metrics["hold_weth"] = {"terminal": 2 * metrics["hold"]["terminal"] - settings.capital,
                            "return": 2 * metrics["hold"]["return"], "resets": 0}
    result = {"calibration_start": train_start, "test_start": test_start, "end_exclusive": test_end,
              "winners": winners, "metrics": metrics, "calibration": calibration,
              "extra_headers": headers.used}
    return result, portfolios if keep_daily else None


def comparison(window):
    timer = window["metrics"]["down_timer"]
    buffer = window["metrics"]["price_buffer"]
    return dict(calibration_start=window["calibration_start"], test_start=window["test_start"],
                end_exclusive=window["end_exclusive"], eta=buffer["rule"]["parameter"],
                timer_minutes=timer["rule"]["parameter"], timer_terminal=timer["terminal"],
                price_buffer_terminal=buffer["terminal"], immediate_terminal=window["metrics"]["immediate"]["terminal"],
                timer_resets=timer["resets"], price_buffer_resets=buffer["resets"],
                timer_minus_price_usdc=timer["terminal"] - buffer["terminal"],
                timer_minus_price_pp=100 * (timer["return"] - buffer["return"]))


def plot_windows(out, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    returns = [row["timer_minus_price_pp"] for row in rows]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.bar(range(len(rows)), returns, color=["#14756d" if value >= 0 else "#9b4936" for value in returns])
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_xticks(range(len(rows)), [row["test_start"][5:] for row in rows])
    ax.set_xlabel("Начало 30-дневного теста, 2026 г. (UTC)")
    ax.set_ylabel("Таймер минус ценовой буфер, п.п.")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(out / "walk_forward.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/ethereum"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/buffers_2026/down_buffers"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--online", action="store_true", help="Retrieve missing archive block timestamps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    settings = Settings(tau=5)
    rolling = windows()
    holdout = (CALIBRATION_START, HOLDOUT_START, END)
    headers = get_headers(args.processed, args.online)
    for filename in ("holdout.json", "walk_forward.json"):
        saved = args.out / filename
        if saved.exists():
            prior = read_json(saved)
            if prior["events_sha256"] == verified["events_sha256"]:
                headers.rows.update(prior["extra_headers"])
    add_boundaries(args.processed, verified, (day for _, start, end in rolling for day in (start, end)), headers)
    metadata = {"settings": asdict(settings), "grids": GRIDS, "fractal_defi": version("fractal-defi"),
                "events_sha256": verified["events_sha256"], "raw_manifest_sha256": verified["raw_manifest_sha256"],
                "implementation": implementation_hashes(),
                "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "target": "terminal_marked_usdc",
                "tie_break": "Terminal at cent precision, then fewer resets and smaller buffer"}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(evaluate, args.processed, verified, settings, span, headers.rows,
                               args.online, span == holdout): span for span in (holdout, *rolling)}
        results = []
        extra_headers = dict(headers.used)
        for task in as_completed(pending):
            span = pending[task]
            result, portfolios = task.result()
            row = comparison(result)
            print(f"{span[1]} ({span[0]} calibration start): η={row['eta']}, T={row['timer_minutes']} min, "
                  f"timer minus price={row['timer_minus_price_usdc']:+,.2f} USDC", flush=True)
            if span == holdout:
                store_json(args.out / "holdout.json", {**metadata, **result})
                write_rows(args.out / "holdout.csv", [dict(
                    strategy=name, parameter=metric.get("rule", {}).get("parameter"),
                    **{key: metric.get(key) for key in METRICS},
                ) for name, metric in result["metrics"].items()])
                write_daily(args.out, portfolios)
            else:
                extra_headers.update(result.pop("extra_headers"))
                results.append(result)

    results.sort(key=lambda result: result["test_start"])
    rows = [comparison(result) for result in results]
    write_rows(args.out / "walk_forward.csv", rows)
    differences = [round(row["timer_minus_price_usdc"], 2) for row in rows]
    store_json(args.out / "walk_forward.json", {
        **metadata, "train_days": TRAIN_DAYS, "test_days": TEST_DAYS, "windows": results,
        "boundaries": {day: verified["limits"][day]["previous"] for day in sorted(
            {day for _, start, end in rolling for day in (start, end)})},
        "extra_headers": extra_headers,
        "summary": {"timer_wins": sum(value > 0 for value in differences),
                    "ties": differences.count(0), "timer_losses": sum(value < 0 for value in differences),
                    "median_delta_pp": median(row["timer_minus_price_pp"] for row in rows),
                    "worst_window": min(rows, key=lambda row: row["timer_minus_price_pp"])},
    })
    plot_windows(args.out, rows)


if __name__ == "__main__":
    main()
