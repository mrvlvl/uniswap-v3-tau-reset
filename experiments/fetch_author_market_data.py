"""Download the authors' control CSVs and their matching Binance spot pairs for 2026."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

AUTHOR_FILES = {
    "eth_usdc_23_24_1m_F.csv": "1HIUSYc_9h2qqCl9rvjLFCt9ymjctZ8FV",
    "btc_usdc_23_24_1m_F.csv": "1NUK7OPXNk0K_1Iyw8GQx4p9JcN2gY1no",
}
BINANCE = "https://data.binance.vision/data/spot"
PERIODS = [*(f"2026-{m:02d}" for m in range(2, 12)), *(f"2026-12-{d:02d}" for d in range(1, 10))]


def archives():
    for symbol in ("ETHUSDC", "BTCUSDC"):
        for period in PERIODS:
            frequency = "monthly" if len(period) == 7 else "daily"
            name = f"{symbol}-1m-{period}.zip"
            yield name, f"{BINANCE}/{frequency}/klines/{symbol}/1m/{name}"
    for name, file_id in AUTHOR_FILES.items():
        yield name, f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def fetch(out, name, url):
    path = out / name
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".partial")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "150", url, "-o", str(temp)],
                       check=True)
        if path.suffix == ".zip":
            with ZipFile(temp) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Corrupt archive {name}")
        else:
            with temp.open("rb") as stream:
                if stream.readline().strip() != b"time,close,volume":
                    raise ValueError(f"Unexpected author CSV header: {name}")
        temp.replace(path)
    digest = sha256(path.read_bytes()).hexdigest()
    print(name, path.stat().st_size, flush=True)
    return dict(name=name, url=url, sha256=digest, bytes=path.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/author_port"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda item: fetch(args.out, *item), archives()))
    (args.out / "manifest.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
