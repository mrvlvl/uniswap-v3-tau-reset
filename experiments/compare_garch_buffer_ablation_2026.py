"""Replay immediate GARCH at the winning buffer and timer k values."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np

from calibrate_buffers_2026 import get_headers, write_rows
from compare_adaptive_width_2026 import OUT as ADAPTIVE_REFERENCE, PROCESSED, SETTINGS, archive_headers
from compare_exit_widths_2026 import OUT as WIDTH_REFERENCE
from compare_fixed_width_buffers_2026 import GARCH_OUT as BUFFER_REFERENCE, portfolio_for
from compare_garch_buffer_grid_2026 import OUT as JOINT_REFERENCE, digest
from tau_reset.adaptive import WidthRule
from tau_reset.chain import WARMUP, read_json, store_json, utc
from tau_reset.replay import assert_digest
from tau_reset.simulate import events, implementation_hashes, run
from tau_reset.volatility import STEP, candle_closes, garch_forecast, log_returns, realized

OUT = Path("experiments/results/garch_buffer_ablation_2026")
BUFFER_MODELS = ("price_buffer", "down_timer")


def replay_window(processed, verified, window, forecast, cached_headers, online):
    start, end = window["test_start"], window["end_exclusive"]
    reference = window["metrics"]["immediate"]
    ks = sorted({reference["rule"]["parameter"], *(window["winners"][kind]["k"] for kind in BUFFER_MODELS)})
    names = {k: f"immediate_k{k:g}" for k in ks}
    variants = [(names[k], WidthRule("garch_exit", k, forecast), SETTINGS) for k in ks]
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    metrics, _ = run(processed, verified, variants, start, end, headers, portfolio_factory=portfolio_for)
    for result in metrics.values():
        result.pop("execution_blocks")
    if json.loads(json.dumps(metrics[names[reference["rule"]["parameter"]]])) != reference:
        raise ArithmeticError(f"Immediate control differs from the joint experiment for {start}")

    rows = []
    baseline = reference["terminal"]
    for kind in BUFFER_MODELS:
        pair = window["winners"][kind]
        k, buffer = pair["k"], pair["buffer"]
        matched = metrics[names[k]]["terminal"]
        delayed = window["metrics"][kind]["terminal"]
        if not buffer and matched != delayed:
            raise ArithmeticError(f"Zero delay differs from matched immediate GARCH for {start} {kind}")
        width_effect, delay_effect = matched - baseline, delayed - matched
        total = delayed - baseline
        if not math.isclose(total, width_effect + delay_effect, abs_tol=0.005, rel_tol=0):
            raise ArithmeticError(f"Effects do not sum to the total for {start} {kind}")
        rows.append(dict(test_start=start, end_exclusive=end, strategy=kind, reference_k=reference["rule"]["parameter"],
                         selected_k=k, price_buffer_usdc=buffer * SETTINGS.width if kind == "price_buffer" else 0,
                         timer_minutes=buffer if kind == "down_timer" else 0, reference_terminal_usdc=baseline,
                         matched_immediate_terminal_usdc=matched, buffered_terminal_usdc=delayed,
                         delta_k_usdc=width_effect, delta_delay_usdc=delay_effect, delta_total_usdc=total))
    print(f"{start}: replayed immediate GARCH at k={', '.join(f'{k:g}' for k in ks)}", flush=True)
    return dict(test_start=start, end_exclusive=end, immediate_metrics=list(metrics.values()),
                comparison=rows, extra_headers=headers.used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--joint", type=Path, default=JOINT_REFERENCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--online", action="store_true", help="Fetch missing archival block timestamps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    event_path = args.processed / "events.jsonl.gz"
    assert_digest(event_path, verified["events_sha256"])
    source_path = args.joint / "results.json"
    diagnostics_path = args.joint / "garch_diagnostics.json"
    joint = read_json(source_path)
    diagnostics = read_json(diagnostics_path)
    width = read_json(WIDTH_REFERENCE / "results.json")
    if (joint["events_sha256"] != verified["events_sha256"] or joint["settings"] != asdict(SETTINGS)
            or joint["references"][str(WIDTH_REFERENCE / "results.json")] != digest(WIDTH_REFERENCE / "results.json")):
        raise ValueError("Reference must match the archive, execution assumptions and original calibration")

    headers = archive_headers(args.processed, verified, args.online)
    for day, previous in width["boundaries"].items():
        if day not in verified["limits"]:
            verified["limits"][day] = {"previous": previous}
        elif verified["limits"][day]["previous"] != previous:
            raise ValueError(f"Archive boundary disagrees with reference at {day}")
    for directory in (ADAPTIVE_REFERENCE, WIDTH_REFERENCE, BUFFER_REFERENCE, args.joint, args.out):
        path = directory / "execution_headers.json"
        if path.exists():
            archived = read_json(path)
            if archived["events_sha256"] == verified["events_sha256"]:
                headers.rows.update(archived["headers"])

    windows = joint["windows"]
    begin, stop = utc(WARMUP), utc(windows[-1]["end_exclusive"])
    closes = np.fromiter(candle_closes(events(event_path), begin, stop, verified["initial"]["sqrt_price"]), dtype=float)
    if len(closes) != (stop - begin) // STEP:
        raise ValueError("5-minute closing prices do not cover the archive")
    returns = log_returns(closes, begin)
    rv = realized(returns)
    forecasts = []
    for window in windows:
        start, end = window["test_start"], window["end_exclusive"]
        forecast, fits = garch_forecast(returns, rv, [utc(start)], utc(end), require_full=True)
        if fits != diagnostics[start]["test"]:
            raise ValueError(f"Frozen GARCH differs from the joint experiment for {start}")
        forecasts.append(forecast)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(replay_window, args.processed, verified, w, f, headers.rows, args.online)
                for w, f in zip(windows, forecasts, strict=True)]
        results = [job.result() for job in jobs]
    write_rows(args.out / "comparison.csv", [row for result in results for row in result["comparison"]])
    store_json(args.out / "execution_headers.json", {"events_sha256": verified["events_sha256"],
               "headers": {key: header for w in results for key, header in w["extra_headers"].items()}})
    store_json(args.out / "results.json", dict(
        events_sha256=verified["events_sha256"], raw_manifest_sha256=verified["raw_manifest_sha256"],
        reference_sha256=digest(source_path), forecast_diagnostics_sha256=digest(diagnostics_path),
        script_sha256=digest(Path(__file__)), implementation=implementation_hashes(), settings=asdict(SETTINGS),
        versions={package: version(package) for package in ("fractal-defi", "numpy", "scipy")},
        windows=[{key: w[key] for key in ("test_start", "end_exclusive", "comparison", "immediate_metrics")}
                 for w in results],
    ))


if __name__ == "__main__":
    main()
