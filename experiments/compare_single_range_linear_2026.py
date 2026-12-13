"""Calibrate one LP position on the dollar grid and compare with matched GARCH strategies."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from calibrate_buffers_2026 import METRICS, TAUS, get_headers, write_rows
from compare_adaptive_width_2026 import (
    OUT as ADAPTIVE_REFERENCE, PRIOR_RESULTS, PROCESSED, SETTINGS, archive_headers, attribution, output_rows, summarize,
)
from compare_down_buffers_2026 import GRIDS, windows
from compare_exit_widths_2026 import OUT as WIDTH_REFERENCE
from compare_fixed_width_buffers_2026 import GARCH_OUT as BUFFER_REFERENCE
from compare_garch_buffer_ablation_2026 import OUT as MATCHED_REFERENCE
from compare_garch_buffer_grid_2026 import OUT as GARCH_REFERENCE, digest
from tau_reset.chain import UTC, read_json, store_json
from tau_reset.replay import assert_digest
from tau_reset.simulate import SingleRangePortfolio, implementation_hashes, run
from tau_reset.strategy import Rule

OUT = Path("experiments/results/single_range_linear_2026")
LINEAR_GRIDS = {"immediate": (0,), **GRIDS}
CONTRASTS = tuple((f"linear_{kind}", f"garch_{kind}") for kind in LINEAR_GRIDS)
INTERNAL = (("linear_price_buffer", "linear_immediate"), ("linear_down_timer", "linear_immediate"))


def calibrate_tau(processed, verified, span, tau, cached_headers, online):
    train, start, _ = span
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    settings = replace(SETTINGS, tau=tau)
    grid = [(kind, value, f"{kind}_{value}" if value else "immediate")
            for kind, values in LINEAR_GRIDS.items() for value in values]
    variants = [("immediate", Rule("immediate"), settings)]
    variants.extend((name, Rule(kind, value), settings) for kind, value, name in grid if value)
    scores, _ = run(processed, verified, variants, train, start, headers, detailed=False,
                    portfolio_factory=SingleRangePortfolio)
    print(f"{start}: joint calibration for tau={tau} completed", flush=True)
    return dict(rows=[dict(strategy=kind, tau=tau, parameter=value, **{key: scores[name][key] for key in METRICS})
                      for kind, value, name in grid], extra_headers=headers.used)


def test_window(processed, verified, reference, grid, cached_headers, online):
    train, start, stop = (reference[key] for key in ("calibration_start", "test_start", "end_exclusive"))
    expected = {(kind, tau, value) for kind, values in LINEAR_GRIDS.items() for tau in TAUS for value in values}
    if {(r["strategy"], r["tau"], r["parameter"]) for r in grid} != expected or len(grid) != len(expected):
        raise ValueError(f"Linear grid is incomplete for {start}")
    winners = {kind: max((row for row in grid if row["strategy"] == kind),
                         key=lambda r: (r["terminal"], -r["resets"], -r["tau"], -r["parameter"]))
               for kind in LINEAR_GRIDS}
    headers = get_headers(processed, online)
    headers.rows.update(cached_headers)
    variants = [(f"linear_{kind}", Rule(kind, row["parameter"]), replace(SETTINGS, tau=row["tau"]))
                for kind, row in winners.items()]
    metrics, portfolios = run(processed, verified, variants, start, stop, headers, portfolio_factory=SingleRangePortfolio)
    for value in metrics.values():
        value.pop("execution_blocks")
    metrics.update({f"garch_{kind}": reference["metrics"][kind] for kind in LINEAR_GRIDS})
    daily = [dict(test_start=start, strategy=p.name, day=datetime.fromtimestamp(row[0], UTC).date().isoformat(),
                  capital=row[1], regime=row[3]) for p in portfolios for row in p.days]
    print(f"{start}: linear tests at tau={', '.join(str(row['tau']) for row in winners.values())} completed", flush=True)
    return dict(calibration_start=train, test_start=start, end_exclusive=stop, terminal_price=reference["terminal_price"],
                winners=winners, metrics=metrics, daily=daily, extra_headers=headers.used)


def plot(out, spans, deltas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    colors = ("#3969a0", "#237964", "#ad7333")
    for index, ((model, benchmark), label) in enumerate(zip(
            CONTRASTS, ("Немедленный перенос", "Ценовой буфер", "Таймер"), strict=True)):
        values = [row["delta_pp"] for row in deltas if row["strategy"] == model and row["reference"] == benchmark]
        x = [i + (index - 1) * 0.24 for i in range(len(spans))]
        ax.bar(x, values, width=0.23, color=colors[index], label=label)
        zeros = [p for p, value in zip(x, values, strict=True) if value == 0]
        if zeros:
            ax.scatter(zeros, [0] * len(zeros), color=colors[index], s=22, zorder=3)
    ax.axhline(0, color="#303030", linewidth=0.8)
    ax.set_xticks(range(len(spans)), [span[1][5:] for span in spans])
    ax.set_xlabel("Начало 30-дневного теста, 2026 г. (UTC)")
    ax.set_ylabel("Линейная ширина минус GARCH, п.п.")
    ax.use_sticky_edges = False
    ax.margins(y=0.07)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.savefig(out / "return_differences.png", dpi=170)
    plt.close(fig)


def save_outputs(out, metadata, spans, grids, results, used_headers):
    calibration = [
        dict(calibration_start=train, test_start=start,
             selected=(row == result["winners"][row["strategy"]]),
             **{key: row[key] for key in ("strategy", "tau", "parameter", *METRICS)})
        for (train, start, _), result in zip(spans, results, strict=True)
        for row in sorted(grids[start], key=lambda r: (r["strategy"], r["tau"], r["parameter"]))
    ]
    test_rows = list(output_rows(results))
    by_start = {w["test_start"]: w for w in results}
    for row in test_rows:
        scheme, name = row["strategy"].split("_", 1)
        stats = by_start[row["test_start"]]["metrics"][row["strategy"]]
        rule, settings = stats["rule"], stats["settings"]
        tau = settings["tau"] if scheme == "linear" else None
        delay = rule["parameter"] if scheme == "linear" else rule.get("buffer", 0)
        row["width_model"] = scheme
        row["tau"] = tau
        row["nominal_width_usdc"] = (2 * tau + 1) * settings["width"] if tau is not None else None
        row["k"] = rule["parameter"] if scheme == "garch" else None
        row["price_buffer_usdc"] = delay * SETTINGS.width if name == "price_buffer" else 0
        row["timer_minutes"] = delay if name == "down_timer" else 0
        if scheme == "linear":
            # The original grid replay reports total resets without splitting them by side.
            for key in ("exit_up", "exit_down", "baseline_up", "baseline_down"):
                row[key] = None
    contrasts = (*CONTRASTS, *INTERNAL)
    deltas = list(attribution(results, contrasts))
    write_rows(out / "calibration.csv", calibration)
    write_rows(out / "window_metrics.csv", test_rows)
    write_rows(out / "attribution.csv", deltas)
    write_rows(out / "daily_linear.csv", [{key: row[key] for key in ("test_start", "strategy", "day", "capital", "regime")}
                                         for w in results for row in w["daily"]])
    plot(out, spans, deltas)
    for result in results:
        used_headers.update(result["extra_headers"])
    store_json(out / "execution_headers.json", {"events_sha256": metadata["events_sha256"], "headers": used_headers})
    store_json(out / "results.json", {**metadata, "summary": summarize(deltas, contrasts),
               "windows": [{key: w[key] for key in ("calibration_start", "test_start", "end_exclusive", "terminal_price",
                                                     "winners", "metrics")} for w in results]})


def capital_rows(results, width, holds):
    """Align the six active models and three passive controls by test window."""
    for result, width_window, hold_window in zip(results, width["windows"], holds["windows"], strict=True):
        for key in ("test_start", "end_exclusive"):
            if result[key] != width_window[key] or result[key] != hold_window[key]:
                raise ValueError(f"Passive controls are dated differently for {result['test_start']}")
        if result["terminal_price"] != width_window["terminal_price"]:
            raise ValueError(f"Passive controls use a different end price for {result['test_start']}")
        passive = width_window["metrics"]
        weth = hold_window["metrics"]["hold_weth"]["terminal"]
        # At a common start and end price, the 50/50 portfolio provides a cross-check on 100% WETH.
        if abs(weth - (2 * passive["hold"]["terminal"] - SETTINGS.capital)) >= 0.005:
            raise ValueError(f"Buy-and-hold valuations disagree for {result['test_start']}")
        yield dict(test_start=result["test_start"], end_exclusive=result["end_exclusive"],
                   **{name: row["terminal"] for name, row in result["metrics"].items()},
                   v2=passive["v2"]["terminal"], passive_v3=passive["passive_v3"]["terminal"], hold_weth=weth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--reference", type=Path, default=GARCH_REFERENCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--online", action="store_true", help="Fetch missing archival block timestamps")
    parser.add_argument("--resume", action="store_true", help="Reuse matching calibration shards")
    parser.add_argument("--calibrate-only", action="store_true", help="Save calibration shards before the GARCH tests are ready")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    verified = read_json(args.processed / "verified.json")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])
    reference_path = args.reference / "results.json"
    spans = windows()
    if not args.calibrate_only:
        reference = read_json(reference_path)
        reference_spans = [(w["calibration_start"], w["test_start"], w["end_exclusive"]) for w in reference["windows"]]
        if (reference_spans != spans or reference["events_sha256"] != verified["events_sha256"]
                or reference["settings"] != asdict(SETTINGS)):
            raise ValueError("GARCH reference must use the same archive, execution settings and windows")
    headers = archive_headers(args.processed, verified, args.online)
    width_path = WIDTH_REFERENCE / "results.json"
    hold_path = PRIOR_RESULTS / "down_buffers" / "walk_forward.json"
    boundary_reference = read_json(width_path)
    hold_reference = read_json(hold_path)
    for passive in (boundary_reference, hold_reference):
        if (passive["events_sha256"] != verified["events_sha256"] or passive["settings"] != asdict(SETTINGS)):
            raise ValueError("Passive controls must use the same archive and execution settings")
    for day, previous in boundary_reference["boundaries"].items():
        if day not in verified["limits"]:
            verified["limits"][day] = {"previous": previous}
        elif verified["limits"][day]["previous"] != previous:
            raise ValueError(f"Archive boundary disagrees with reference at {day}")
    for directory in (ADAPTIVE_REFERENCE, WIDTH_REFERENCE, BUFFER_REFERENCE, MATCHED_REFERENCE, args.reference, args.out):
        path = directory / "execution_headers.json"
        if path.exists():
            archived = read_json(path)
            if archived["events_sha256"] == verified["events_sha256"]:
                headers.rows.update(archived["headers"])
    metadata = dict(events_sha256=verified["events_sha256"], raw_manifest_sha256=verified["raw_manifest_sha256"],
                    settings=asdict(SETTINGS), taus=list(TAUS),
                    grids={kind: list(values) for kind, values in LINEAR_GRIDS.items()},
                    windows_selected=[list(span) for span in spans], single_position=True, retrospective=True,
                    implementation=implementation_hashes(), script_sha256=digest(Path(__file__)),
                    versions={p: version(p) for p in ("fractal-defi", "matplotlib")})
    cache = args.processed / OUT.name
    cache.mkdir(exist_ok=True)
    grids = {span[1]: [] for span in spans}
    tasks, used_headers, errors = [], {}, []
    for span in spans:
        for tau in TAUS:
            path = cache / f"{span[1]}_tau{tau}.json"
            saved = read_json(path) if args.resume and path.exists() else None
            if saved and saved["metadata"] == metadata:
                grids[span[1]].extend(saved["result"]["rows"])
                used_headers.update(saved["result"]["extra_headers"])
            else:
                tasks.append((span, tau, path))
    print(f"Linear calibration needs {len(tasks)} window/tau jobs", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(calibrate_tau, args.processed, verified, span, tau, headers.rows, args.online):
                (span[1], tau, path) for span, tau, path in tasks}
        for job in as_completed(jobs):
            start, tau, path = jobs[job]
            error = job.exception()
            if error is not None:
                errors.append(RuntimeError(f"{start} tau={tau}: {error}"))
                continue
            result = job.result()
            store_json(path, {"metadata": metadata, "result": result})
            grids[start].extend(result["rows"])
            used_headers.update(result["extra_headers"])
        if errors:
            raise ExceptionGroup("Linear calibration incomplete", errors)
        if args.calibrate_only:
            return
        known = {**headers.rows, **used_headers}
        tests = [pool.submit(test_window, args.processed, verified, w, grids[w["test_start"]], known, args.online)
                 for w in reference["windows"]]
        results = [job.result() for job in tests]
    capital = list(capital_rows(results, boundary_reference, hold_reference))
    save_outputs(args.out, {**metadata, "reference_sha256": digest(reference_path),
                            "passive_reference_sha256": {str(path): digest(path) for path in
                                                                    (width_path, hold_path)}},
                 spans, grids, results, used_headers)
    write_rows(args.out / "capital_by_window.csv", capital)


if __name__ == "__main__":
    main()
