"""Compare the selected width with a passive position of the same width."""

import argparse
from dataclasses import replace
from pathlib import Path

from tau_reset.chain import read_json, store_json
from tau_reset.replay import assert_digest
from tau_reset.simulate import Headers, run
from tau_reset.strategy import Rule, Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/ethereum"))
    parser.add_argument("--results", type=Path, default=Path("experiments/results/buffers_2026"))
    args = parser.parse_args()
    calibration_file = args.results / "calibration.json"
    calibration = read_json(calibration_file)
    holdout = read_json(args.results / "test.json")
    verified = read_json(args.processed / "verified.json")
    assert_digest(calibration_file, holdout["calibration_sha256"])
    if verified["events_sha256"] != holdout["events_sha256"]:
        raise ValueError("The replay does not match the saved comparison")
    assert_digest(args.processed / "events.jsonl.gz", verified["events_sha256"])

    settings = Settings(**calibration["settings"])
    widths = sorted({winner["tau"] for winner in calibration["winners"].values()})
    variants = [(f"passive_tau_{tau}", Rule("passive"), replace(settings, tau=tau)) for tau in widths]
    variants.append(("hold_50_50", Rule("hold"), settings))
    headers = Headers(args.processed / "execution_headers.json", None)
    headers.rows.update(calibration["extra_headers"])
    headers.rows.update(holdout["extra_headers"])

    results = {}
    for label, saved in (("calibration", calibration), ("holdout", holdout)):
        metrics, _ = run(args.processed, verified, variants, saved["start"], saved["end_exclusive"], headers)
        results[label] = {"start": saved["start"], "end_exclusive": saved["end_exclusive"], "metrics": metrics}
        for name, row in metrics.items():
            print(f"{label}, {name}: {row['terminal']:,.2f} USDC", flush=True)
    store_json(args.results / "width_diagnostic.json", {
        "calibration_sha256": holdout["calibration_sha256"], "events_sha256": verified["events_sha256"],
        "results": results,
    })


if __name__ == "__main__":
    main()
