"""Resumable archival Ethereum acquisition for the Tau-Reset experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urlsplit

UTC = timezone.utc
WARMUP = "2025-12-02"
START = "2025-12-10"
TEST = "2026-02-10"
END = "2026-12-10"  # Exclusive

V3 = "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"
V3_FACTORY = "0x1f98431c8ad98523631ae4a59f267346ea31f984"
V2_FACTORY = "0x5c69bee701ef814a2b6a3edd4b1652cb9cc5aa6f"
USDC = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
MULTICALL = "0xca11bde05977b3631167028862be2a173976ca11"
ZERO = "0x" + "0" * 64
DEFAULT_RPC = "https://mainnet.gateway.tenderly.co"

SWAP = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
MINT = "0x7a53080ba414158be7ec69b987b5fb7d07dee101fe85488f0853ae16239d0bde"
BURN = "0x0c396cd989a39f4459b5fa1aed6a9a8dcdbc45908acfd67e028cd568da98982c"
SET_FEE = "0x973d8d92bb299f4af6ce49b52a8adb85ae46b9f214c4c4fc06ac77401237b133"
FLASH = "0xbdbdb71d7860376ba52b25a5028beea23581364a40522f6bcfb86bb1f2dca633"
SYNC = "0x1c411e9a96e071241c2f21f7726b17ae89e3cab4c78be50e062b03a9fffbbad1"
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"


def utc(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


def word(value):
    return (value % (1 << 256)).to_bytes(32, "big").hex()


def decode(data):
    if not data.startswith("0x") or (len(data) - 2) % 64:
        raise ValueError("Malformed ABI words")
    return [int(data[i:i + 64], 16) for i in range(2, len(data), 64)]


def signed(value):
    return value - (1 << 256) if value >= (1 << 255) else value


def store_json(path, value):
    data = json.dumps(value, separators=(",", ":"), sort_keys=True).encode() + b"\n"
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=4, mtime=0)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(data)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


class RpcError(RuntimeError):
    pass


class Rpc:
    def __init__(self, url):
        self.url = url
        self.host = urlsplit(url).hostname

    def request(self, requests, batch=False):
        body = [
            {"jsonrpc": "2.0", "id": i, "method": method, "params": params}
            for i, (method, params) in enumerate(requests)
        ]
        payload = json.dumps(body if batch else body[0]).encode()
        # curl uses the operating system trust store, including on macOS.
        for attempt in range(6):
            response = subprocess.run(
                ["curl", "-sS", "--compressed", "--max-time", "75",
                 "-H", "Content-Type: application/json", "--data-binary", "@-", self.url],
                input=payload, capture_output=True, check=False,
            )
            try:
                raw = json.loads(response.stdout)
                items = raw if isinstance(raw, list) else [raw]
                if not all(isinstance(item, dict) for item in items):
                    raise ValueError("Non-object RPC response")
            except ValueError:
                items = []
            transient = False
            for item in items:
                if "error" in item:
                    error = item["error"]
                    detail = str(error).replace(self.url, self.host or "<rpc>")
                    if error.get("code") in (429, -32603, -32002) or "rate limit" in detail.lower():
                        transient = True
                    else:
                        raise RpcError(detail)
            if items and not transient:
                by_id = {item["id"]: item["result"] for item in items}
                if len(by_id) == len(body) and all(i in by_id for i in range(len(body))):
                    return [by_id[i] for i in range(len(body))]
            if attempt < 5:
                time.sleep(min(2 ** attempt, 12))
        raise RpcError(f"{self.host}: incomplete or unavailable RPC response")

    def get(self, method, *params):
        return self.request([(method, list(params))])[0]

    def header(self, block):
        tag = hex(block) if isinstance(block, int) else block
        raw = self.get("eth_getBlockByNumber", tag, False)
        if raw is None:
            raise RpcError(f"Missing header at {tag}")
        return {
            "block": int(raw["number"], 16), "timestamp": int(raw["timestamp"], 16),
            "hash": raw["hash"], "parent": raw["parentHash"], "base_fee": int(raw["baseFeePerGas"], 16),
        }

    def call(self, address, data, block):
        return self.get("eth_call", {"to": address, "data": "0x" + data}, hex(block))

    def multicall(self, calls, block):
        if not calls:
            return []
        tuples = []
        offsets = []
        offset = 32 * len(calls)
        for address, data in calls:
            encoded = address[2:].zfill(64) + word(64) + word(len(data) // 2)
            encoded += data.ljust((len(data) + 63) // 64 * 64, "0")
            offsets.append(word(offset))
            tuples.append(encoded)
            offset += len(encoded) // 2
        result = bytes.fromhex(self.call(
            MULTICALL, "252dba42" + word(32) + word(len(calls)) + "".join(offsets + tuples), block
        )[2:])
        integer = lambda pos: int.from_bytes(result[pos:pos + 32], "big")
        array = integer(32)
        if integer(0) != block or integer(array) != len(calls):
            raise RpcError(f"Invalid multicall response at {block}")
        output = []
        for i in range(len(calls)):
            pivot = array + 32 + integer(array + 32 * (i + 1))
            length = integer(pivot)
            if not length or pivot + 32 + length > len(result):
                raise RpcError(f"Invalid multicall payload at {block}")
            output.append(decode("0x" + result[pivot + 32:pivot + 32 + length].hex()))
        return output

    def logs(self, left, right, address, topics):
        query = {"address": address, "fromBlock": hex(left), "toBlock": hex(right), "topics": topics}
        try:
            return self.get("eth_getLogs", query)
        except RpcError as exc:
            if left == right or not any(marker in str(exc).lower() for marker in
                                        ("block range", "more than", "size limit", "too many results")):
                raise
            mid = (left + right) // 2
            return self.logs(left, mid, address, topics) + self.logs(mid + 1, right, address, topics)


def locate_dates(rpc, days, finalized):
    current = finalized
    result = {}
    for day in sorted(days, reverse=True):
        target = utc(day)
        if current["timestamp"] < target:
            raise ValueError(f"{day} UTC is after the finalized height")
        right = current
        # The previous landmark bounds this interval. A 13-second guess brackets most dates.
        guess = max(0, right["block"] - max(1, (right["timestamp"] - target) // 13))
        left = rpc.header(guess)
        if left["timestamp"] >= target:
            right, left = left, rpc.header(max(0, right["block"] - (right["timestamp"] - target) // 9 - 128))
        if left["timestamp"] >= target:
            left = rpc.header(12_965_000)  # London, before any configured period
        while right["block"] - left["block"] > 1:
            fraction = (target - left["timestamp"]) / (right["timestamp"] - left["timestamp"])
            lower, upper = left["block"], right["block"]
            # Keep interpolation away from pathological boundaries after skipped slots.
            margin = max(1, (upper - lower) // 16)
            mid = min(upper - margin, max(lower + margin, lower + int(fraction * (upper - lower))))
            header = rpc.header(mid)
            if header["timestamp"] < target:
                left = header
            else:
                right = header
        if not left["timestamp"] < target <= right["timestamp"] or right["parent"] != left["hash"]:
            raise ValueError(f"Missing canonical UTC boundary for {day}")
        result[day] = {"first": right, "previous": left}
        current = right
    return result


def basic_state(rpc, v2, block):
    calls = [(V3, selector) for selector in ("3850c7bd", "1a686502", "f3058399", "46141319")]
    calls.extend((v2, selector) for selector in ("0902f1ac", "18160ddd"))
    slot, active, growth0, growth1, reserves, supply = rpc.multicall(calls, block)
    return {
        "block": block, "sqrt_price": slot[0], "tick": signed(slot[1]),
        "protocol": [slot[5] & 15, slot[5] >> 4], "liquidity": active[0],
        "growth": [growth0[0], growth1[0]], "reserves": reserves[:2], "supply": supply[0],
    }


def snapshot(rpc, v2, block, spacing):
    state = basic_state(rpc, v2, block)
    first, last = -(887272 // spacing) // 256, (887272 // spacing) // 256
    words = list(range(first, last + 1))
    indexes = []
    for i in range(0, len(words), 96):
        page = words[i:i + 96]
        values = rpc.multicall([(V3, "5339c296" + word(index)) for index in page], block)
        for index, (bits,) in zip(page, values, strict=True):
            while bits:
                bit = (bits & -bits).bit_length() - 1
                indexes.append((index * 256 + bit) * spacing)
                bits &= bits - 1
    state["ticks"] = []
    for i in range(0, len(indexes), 96):
        page = indexes[i:i + 96]
        values = rpc.multicall([(V3, "f30dba93" + word(tick)) for tick in page], block)
        for tick, record in zip(page, values, strict=True):
            if record[7] != 1 or record[0] == 0:
                raise ValueError(f"Bitmap disagrees with initialized tick {tick}")
            state["ticks"].append([tick, record[0], signed(record[1])])
    return state


def order(log):
    return tuple(int(log[key], 16) for key in ("blockNumber", "transactionIndex", "logIndex"))


def fetch_chunk(rpc, v2, raw, left, right):
    name = f"logs-{left}-{right}.json.gz"
    path = raw / name
    if not path.exists():
        logs = rpc.logs(left, right, V3, [[SWAP, MINT, BURN, SET_FEE, FLASH]])
        logs += rpc.logs(left, right, v2, [[SYNC, TRANSFER]])
        logs = [
            log for log in logs if log["topics"][0] != TRANSFER
            or (log["topics"][1] == ZERO) != (log["topics"][2] == ZERO)
        ]
        missing = {order(log)[0] for log in logs if "blockTimestamp" not in log}
        fallback = {index: rpc.header(index) for index in sorted(missing)}
        for log in logs:
            index = order(log)[0]
            if "blockTimestamp" not in log:
                header = fallback[index]
                if header["hash"] != log["blockHash"]:
                    raise ValueError(f"Header/log hash differs at {index}")
                log["blockTimestamp"] = hex(header["timestamp"])
        by_id = {}
        for log in logs:
            index, _, log_index = order(log)
            if log["removed"] or not left <= index <= right:
                raise ValueError(f"Invalid log in range {left}–{right}")
            key = index, log_index
            if key in by_id and by_id[key] != log:
                raise ValueError(f"Conflicting duplicate log {key}")
            by_id[key] = log
        ordered = sorted(by_id.values(), key=order)
        store_json(path, {"left": left, "right": right, "logs": ordered})
    else:
        ordered = read_json(path)["logs"]
    checksum = sha256(path.read_bytes()).hexdigest()
    print(f"{left}–{right}: {len(ordered):,} events", flush=True)
    return {"file": name, "left": left, "right": right, "count": len(ordered), "sha256": checksum}


def acquire(raw, rpc, chunk_size, workers, dates=None):
    if dates is None:
        dates = {WARMUP, START, TEST, END}
        dates.update(f"2026-{month:02d}-10" for month in range(1, 12))
    dates = set(dates)
    if len(dates) < 2:
        raise ValueError("Provide at least two distinct UTC dates")
    warmup, end = min(dates), max(dates)
    raw.mkdir(parents=True, exist_ok=True)
    if int(rpc.get("eth_chainId"), 16) != 1:
        raise ValueError("Expected Ethereum mainnet (chain ID 1)")
    meta_path = raw / "boundaries.json"
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta["source"] != rpc.host or meta["chunk_size"] != chunk_size or set(meta["limits"]) != dates:
            raise ValueError("Use the original RPC host, UTC dates and chunk size when resuming")
    else:
        finalized = rpc.header("finalized")
        limits = locate_dates(rpc, dates, finalized)
        v2_call = "e6a43905" + word(int(USDC, 16)) + word(int(WETH, 16))
        start_block = limits[warmup]["previous"]["block"]
        v2 = "0x" + rpc.call(V2_FACTORY, v2_call, start_block)[-40:]
        calls = [(V3_FACTORY, "1698ee82" + v2_call[8:] + word(500))]
        calls.extend((pool, selector) for pool, selector in
                     ((V3, "0dfe1681"), (V3, "d21220a7"), (V3, "ddca3f43"), (V3, "d0c93a7c"),
                      (v2, "0dfe1681"), (v2, "d21220a7")))
        expected = [int(V3, 16), int(USDC, 16), int(WETH, 16), 500, 10, int(USDC, 16), int(WETH, 16)]
        if [row[0] for row in rpc.multicall(calls, start_block)] != expected:
            raise ValueError("Pool identity or configuration differs from protocol")
        meta = {"source": rpc.host, "schema": 1, "chain": 1, "chunk_size": chunk_size,
                "v2": v2, "v3": V3, "finalized": finalized, "limits": limits}
        store_json(meta_path, meta)
        print(f"Finalized date boundaries saved; V2 pair {v2}", flush=True)

    limits = meta["limits"]
    begin = limits[warmup]["first"]["block"]
    stop = limits[end]["first"]["block"]
    pages = [(left, min(stop, left + chunk_size) - 1) for left in range(begin, stop, chunk_size)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_chunk, rpc, meta["v2"], raw, left, right) for left, right in pages]
        state_path = raw / "initial.json.gz"
        if not state_path.exists():
            store_json(state_path, snapshot(rpc, meta["v2"], begin - 1, 10))
        checkpoint_path = raw / "checkpoints.json"
        if not checkpoint_path.exists():
            checks = {day: basic_state(rpc, meta["v2"], limit["previous"]["block"])
                      for day, limit in sorted(limits.items()) if day != warmup}
            store_json(checkpoint_path, checks)
        parts = [task.result() for task in futures]
    files = {path.name: sha256(path.read_bytes()).hexdigest()
             for path in (meta_path, state_path, checkpoint_path)}
    store_json(raw / "manifest.json", {"metadata": files, "parts": parts})
    print(f"Verified download coverage: blocks {begin}–{stop - 1}, {sum(p['count'] for p in parts):,} logs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/ethereum"))
    parser.add_argument("--chunk-size", type=int, default=16_000)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--dates", nargs="+", help="UTC checkpoint dates, from warmup start through exclusive end")
    args = parser.parse_args()
    acquire(args.out, Rpc(os.environ.get("TAU_ETH_RPC", DEFAULT_RPC)), args.chunk_size, args.workers, args.dates)


if __name__ == "__main__":
    main()
