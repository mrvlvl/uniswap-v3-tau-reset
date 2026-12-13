"""Export the small, traceable historical examples used in the whitepaper."""

import argparse
from bisect import bisect_right
import csv
from datetime import datetime
import math
from pathlib import Path

import numpy as np

from author_fee_model import pool_bucket_values, profiles
from reproduce_urusov_tables import CACHE_FIT
from verify_paper_baseline import INPUT_FILES, WIDTH, amounts_per_liquidity, september_swaps, sheet_columns
from tau_reset.chain import UTC, decode, read_json, signed, store_json
from tau_reset.replay import SWAP, PoolReplay, assert_digest, price, sqrt_at_tick
from tau_reset.simulate import Headers, TRACE_HEADER, run
from tau_reset.strategy import Rule, Settings, boundary

INPUTS = Path("report/inputs")
RESULTS = Path("experiments/results")
PROCESSED = Path("data/processed/ethereum")
RAW = Path("data/raw/september_2024")


def write_csv(name, rows):
    with (INPUTS / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def author_example(checkout, swaps):
    cache = checkout / "USDC_ETH_005/tau_5" / CACHE_FIT
    assert_digest(cache, INPUT_FILES["fits"])
    assert_digest(swaps, INPUT_FILES["swaps"])
    trades, _ = september_swaps(swaps, include_transaction=True)
    _, _, means, variances = sheet_columns(cache, "Sheet1", [0, 1, 2, 3])
    prices = trades.price.to_numpy()
    if len(means) != len(prices):
        raise ValueError("Unexpected author fit count")
    # Illustrate the different shapes with a fitted profile varying within the displayed price band.
    row = 571
    if not -3 < means[row] <= 3:
        raise ValueError("Illustrative swap is excluded by the paper's liquidity rule")
    tx = trades.iloc[row]["transaction.id"]
    amount0 = round(trades.iloc[row].amount0 * 1e6)
    amount1 = trades.iloc[row].amount1
    timestamp = trades.index[row]
    state = PoolReplay(read_json(RAW / "initial.json.gz"))
    manifest = read_json(RAW / "manifest.json")
    for item in manifest["parts"]:
        for log in read_json(RAW / item["file"])["logs"]:
            if (log["transactionHash"] == tx and log["topics"][0] == SWAP
                    and int(log["blockTimestamp"], 16) == timestamp):
                a0, a1, sqrt, _, _ = decode(log["data"])
                if amount0 == signed(a0) and math.isclose(amount1, signed(a1) / 1e18, rel_tol=1e-11):
                    return export_profile(state, prices, row, means[row], variances[row], log, sqrt)
            state.event(log)
    raise ValueError("No matching on-chain event for the author example")


def export_profile(state, prices, row, mean, variance, log, sqrt_end):
    p0, p1 = prices[row - 1:row + 1]
    center = round(p1 / WIDTH) * WIDTH
    bottom, top = center - 60, center + 60
    ticks = sorted(state.ticks)
    active = np.cumsum([state.ticks[tick][1] for tick in ticks], dtype=object)
    # Native ticks increase in the inverse of the displayed human price.
    tick_prices = [price(sqrt_at_tick(tick)) for tick in reversed(ticks)]
    marks = sorted({*range(bottom, top + 1, WIDTH), *(p for p in tick_prices if bottom < p < top)})
    midpoint = (np.array(marks[:-1]) + marks[1:]) / 2
    bins = (midpoint // WIDTH).astype(int)
    weights = pool_bucket_values(np.array([[p0]]), np.array([[p1]]), bins[None, :],
                                 np.array([mean]), np.array([variance]), profiles())[0]
    x, y = amounts_per_liquidity(p0, bins * WIDTH, (bins + 1) * WIDTH)
    fit = weights / (p0 * x + y)
    onchain = [active[len(ticks) - bisect_right(tick_prices, p)] / 1e12 for p in midpoint]
    write_csv("september_profile", [
        dict(lower_usdc=left, upper_usdc=right, author_liquidity=fitted, onchain_liquidity=archived)
        for left, right, fitted, archived in zip(marks[:-1], marks[1:], fit, onchain, strict=True)
    ])
    return dict(author_row_zero_based=row, timestamp=datetime.fromtimestamp(int(log["blockTimestamp"], 16), UTC).isoformat(),
                transaction=log["transactionHash"], block=int(log["blockNumber"], 16),
                log_index=int(log["logIndex"], 16), gaussian_mu=float(mean), gaussian_variance=float(variance),
                author_mark=p0, author_trade_price=p1, onchain_initial_price=price(state.sqrt),
                onchain_end_price=price(sqrt_end), author_fits_sha256=INPUT_FILES["fits"],
                author_swaps_sha256=INPUT_FILES["swaps"])


class Trace:
    def __init__(self):
        self.by_minute = {}
        self.actions = []
        self.last = None

    def writerow(self, row):
        point = dict(zip(TRACE_HEADER, row, strict=True))
        if point["center"] is None:
            return
        prev = self.last
        kind = point["event"]
        if kind == "swap":
            if point["due_block"] is not None and (prev is None or prev["due_block"] is None):
                kind = "signal"
            elif point["due_block"] is None and prev is not None:
                if point["timer_start"] is not None and point["timer_start"] != prev["timer_start"]:
                    kind = "wait"
                elif point["timer_start"] is None and prev["timer_start"] is not None and point["side"] == 0:
                    kind = "return"
        if kind != "swap":
            self.actions.append({**point, "event": kind})
        self.by_minute[point["timestamp"] // 60] = point
        self.last = point


def record_trace():
    saved = read_json(RESULTS / "buffers_2026/down_buffers/holdout.json")
    verified = read_json(PROCESSED / "verified.json")
    if saved["events_sha256"] != verified["events_sha256"]:
        raise ValueError("Archive disagrees with saved holdout")
    assert_digest(PROCESSED / "events.jsonl.gz", saved["events_sha256"])
    names = ("immediate", "price_buffer", "down_timer")
    variants, traces = [], {}
    for name in names:
        stats = saved["metrics"][name]
        variants.append((name, Rule(**stats["rule"]), Settings(**stats["settings"])))
        traces[name] = Trace()
    headers = Headers(PROCESSED / "execution_headers.json", None)
    headers.rows.update(saved["extra_headers"])
    metrics, _ = run(PROCESSED, verified, variants, saved["test_start"], saved["end_exclusive"], headers,
                     traces=traces, detailed=False)
    for name in names:
        np.testing.assert_allclose(metrics[name]["terminal"], saved["metrics"][name]["terminal"], atol=0.005, rtol=0)
    return traces, saved


def export_trace(traces, saved):
    episodes = {
        "immediate": next(r for r in traces["immediate"].actions if r["event"] == "execute"),
        "price_buffer": next(r for r in traces["price_buffer"].actions if r["event"] == "signal" and r["side"] < 0),
        "down_timer": next(r for r in traces["down_timer"].actions if r["event"] == "return"
                           and any(q["event"] == "wait" and q["timestamp"] < r["timestamp"]
                                   for q in traces["down_timer"].actions)),
    }
    # For the timer, include the first wait that ended in a return; the other two center on the first action.
    end = episodes["down_timer"]["timestamp"]
    begin = max(r["timestamp"] for r in traces["down_timer"].actions
                if r["event"] == "wait" and r["timestamp"] < end)
    focus = {
        "immediate": (episodes["immediate"]["timestamp"] - 1500, episodes["immediate"]["timestamp"] + 1500),
        "price_buffer": (episodes["price_buffer"]["timestamp"] - 1800, episodes["price_buffer"]["timestamp"] + 1500),
        "down_timer": (begin - 720, end + 720),
    }
    points, events = [], []
    for name, trace in traces.items():
        stats = saved["metrics"][name]
        rule, settings = Rule(**stats["rule"]), Settings(**stats["settings"])
        start, stop = focus[name]
        for kind, collection, target in (("sample", trace.by_minute.values(), points), ("action", trace.actions, events)):
            for row in collection:
                if not start <= row["timestamp"] <= stop:
                    continue
                center = row["center"]
                threshold = (boundary(center - settings.tau - rule.parameter, settings.width)[2]
                             if name == "price_buffer" else "")
                target.append(dict(strategy=name, series=kind, event=row["event"], timestamp=row["timestamp"],
                                   block=row["block"], price=row["price"],
                                   lower=boundary(center - settings.tau, settings.width)[2],
                                   upper=boundary(center + settings.tau + 1, settings.width)[2],
                                   price_threshold=threshold))
    write_csv("november_episodes", sorted(points + events, key=lambda row: (row["strategy"], row["timestamp"])))
    return {name: dict(start=focus[name][0], end=focus[name][1], focal_event=event["timestamp"],
                       focal_block=event["block"]) for name, event in episodes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authors_checkout", type=Path)
    parser.add_argument("author_swaps", type=Path)
    args = parser.parse_args()
    INPUTS.mkdir(parents=True, exist_ok=True)
    profile = author_example(args.authors_checkout, args.author_swaps)
    traces, saved = record_trace()
    store_json(INPUTS / "examples.json", {"profile": profile, "november": export_trace(traces, saved),
                                          "november_archive_sha256": saved["events_sha256"]})


if __name__ == "__main__":
    main()
