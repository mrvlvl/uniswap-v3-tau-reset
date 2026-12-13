"""Reconstruct the V3 swap path and reconcile pool accounting to archive state."""

import argparse
from bisect import bisect_left, bisect_right, insort
from collections import Counter
import gzip
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .chain import BURN, FLASH, MINT, SET_FEE, SWAP, SYNC, TRANSFER, ZERO
from .chain import decode, order, read_json, signed, store_json

Q96 = 1 << 96
Q128 = 1 << 128
MOD = 1 << 256
MIN_TICK = -887272
MAX_TICK = 887272
SPACING = 10
FEE = 500
FEE_DENOMINATOR = 1_000_000
# Uniswap v3-core v1.0.0, libraries/TickMath.sol. Fixed-point powers of sqrt(1.0001)^-1.
TICK_FACTORS = (
    0xfffcb933bd6fad37aa2d162d1a594001, 0xfff97272373d413259a46990580e213a,
    0xfff2e50f5f656932ef12357cf3c7fdcc, 0xffe5caca7e10e4e61c3624eaa0941cd0,
    0xffcb9843d60f6159c9db58835c926644, 0xff973b41fa98c081472e6896dfb254c0,
    0xff2ea16466c96a3843ec78b326b52861, 0xfe5dee046a99a2a811c461f1969c3053,
    0xfcbe86c7900a88aedcffc83b479aa3a4, 0xf987a7253ac413176f2b074cf7815e54,
    0xf3392b0822b70005940c7a398e4b70f3, 0xe7159475a2c29b7443b29c7fa6e889d9,
    0xd097f3bdfd2022b8845ad8f792aa5825, 0xa9f746462d870fdf8a65dc1f90e061e5,
    0x70d869a156d2a1b890bb3df62baf32f7, 0x31be135f97d08fd981231505542fcfa6,
    0x9aa508b5b7a84e1c677de54f3e99bc9, 0x5d6af8dedb81196699c329225ee604,
    0x2216e584f5fa1ea926041bedfe98, 0x48a170391f7dc42444e8fa2,
)


def ceil_div(num, den):
    return (num + den - 1) // den


@lru_cache(maxsize=16384)
def sqrt_at_tick(tick):
    if not MIN_TICK <= tick <= MAX_TICK:
        raise ValueError(f"Tick outside the contract domain: {tick}")
    ratio = Q128
    for bit, factor in enumerate(TICK_FACTORS):
        if abs(tick) & (1 << bit):
            ratio = ratio * factor >> 128
    if tick > 0:
        ratio = (MOD - 1) // ratio
    return ceil_div(ratio, 1 << 32)


def price(sqrt):
    return 10**12 * (Q96 / sqrt) ** 2


def amount_deltas(start, end, liquidity, down):
    lower, upper = sorted((start, end))
    diff = upper - lower
    amount0_num = liquidity * Q96 * diff
    amount0_den = upper * lower
    amount1_num = liquidity * diff
    if down:
        return ceil_div(amount0_num, amount0_den), amount1_num // Q96
    return ceil_div(amount1_num, Q96), amount0_num // amount0_den


def input_span(start, end, down):
    """Unrounded input up to a common liquidity and Q96 scaling factor."""
    distance = abs(end - start)
    return distance / (start * end) if down else distance


class PoolReplay:
    def __init__(self, state):
        self.sqrt = state["sqrt_price"]
        self.tick = state["tick"]
        self.liquidity = state["liquidity"]
        self.protocol = state["protocol"].copy()
        self.growth = state["growth"].copy()
        self.reserves = state["reserves"]
        self.supply = state["supply"]
        self.ticks = {tick: (gross, net) for tick, gross, net in state["ticks"]}
        self.initialized = sorted(self.ticks)
        self.counts = Counter()
        self.verify_ticks()

    def verify_ticks(self):
        net = sum(net for _, net in self.ticks.values())
        active = sum(self.ticks[tick][1] for tick in self.initialized if tick <= self.tick)
        valid = all(gross > 0 and gross >= abs(net) and tick % SPACING == 0
                    for tick, (gross, net) in self.ticks.items())
        if not valid or net != 0 or active != self.liquidity:
            raise ValueError("Tick snapshot fails active liquidity or liquidityNet invariant")

    def change_position(self, lower, upper, amount):
        if not amount:
            return
        if lower >= upper or lower % SPACING or upper % SPACING:
            raise ValueError("Invalid Mint/Burn tick interval")
        for tick, change in ((lower, amount), (upper, -amount)):
            gross, net = self.ticks.get(tick, (0, 0))
            if gross + amount < abs(net + change):
                raise ValueError("Burn exceeds gross tick liquidity")
            if not gross:
                insort(self.initialized, tick)
            if gross + amount:
                self.ticks[tick] = (gross + amount, net + change)
            else:
                del self.ticks[tick]
                self.initialized.pop(bisect_left(self.initialized, tick))
        if lower <= self.tick < upper:
            self.liquidity += amount

    def next_boundary(self, tick, down):
        compressed = tick // SPACING + (not down)
        word_start = compressed // 256 * 256
        if down:
            edge = word_start * SPACING
            i = bisect_right(self.initialized, compressed * SPACING) - 1
            if i >= 0 and self.initialized[i] >= edge:
                return self.initialized[i]
        else:
            edge = (word_start + 255) * SPACING
            i = bisect_left(self.initialized, compressed * SPACING)
            if i < len(self.initialized) and self.initialized[i] <= edge:
                return self.initialized[i]
        return min(MAX_TICK, max(MIN_TICK, edge))

    def credit_fee(self, token, gross, liquidity):
        divisor = self.protocol[token]
        net = gross - (gross // divisor if divisor else 0)
        if liquidity:
            self.growth[token] = (self.growth[token] + net * Q128 // liquidity) % MOD
        return net

    def swap(self, amount0, amount1, end, tick_end, liquidity_end):
        # A swap composed entirely of one-token fee dust is legal at unchanged price.
        down = end < self.sqrt or (end == self.sqrt and (amount0 > 0 or tick_end < self.tick))
        token = int(not down)
        input_total, output_total = (amount0, -amount1) if down else (amount1, -amount0)
        if input_total < 0 or output_total < 0 or not sqrt_at_tick(tick_end) <= end <= sqrt_at_tick(tick_end + 1):
            raise ValueError("Swap amounts or end tick inconsistent with the specified direction")

        parts = []
        cursor, tick, liquidity = self.sqrt, self.tick, self.liquidity
        input_remaining, output_remaining = input_total, output_total
        while cursor != end or tick != tick_end or input_remaining:
            target_tick = self.next_boundary(tick, down)
            target = sqrt_at_tick(target_tick)
            reached = target >= end if down else target <= end
            new = target if reached else end
            amount_in, amount_out = amount_deltas(cursor, new, liquidity, down)
            if reached:
                fee = ceil_div(amount_in * FEE, FEE_DENOMINATOR - FEE)
            else:
                # The last step of an exact-input swap assigns all residual input to its fee.
                fee = input_remaining - amount_in
                if not cursor == new and fee < ceil_div(amount_in * FEE, FEE_DENOMINATOR - FEE):
                    raise ValueError("Final swap step has less than the contract minimum fee")
                # Exact-output sqrt rounding can model slightly more output than requested.
                amount_out = min(amount_out, output_remaining)
            input_remaining -= amount_in + fee
            output_remaining -= amount_out
            if fee < 0 or input_remaining < 0 or output_remaining < 0:
                raise ValueError("Swap step exceeds logged input/output")
            net = self.credit_fee(token, fee, liquidity)
            if net:
                parts.append([cursor, new, liquidity, net, tick])
            if reached:
                net_liquidity = self.ticks.get(target_tick, (0, 0))[1]
                liquidity += -net_liquidity if down else net_liquidity
                tick = target_tick - int(down)
            else:
                tick = tick_end
            if not reached and new == cursor and not fee and (input_remaining or tick != tick_end):
                raise ValueError("Swap replay made no progress")
            cursor = new
        if (cursor, tick, liquidity, output_remaining) != (end, tick_end, liquidity_end, 0):
            raise ValueError(
                f"Swap terminal state differs: {(cursor, tick, liquidity, output_remaining)}"
                f" != {(end, tick_end, liquidity_end, 0)}"
            )
        self.sqrt, self.tick, self.liquidity = end, tick_end, liquidity_end
        return token, parts

    def event(self, log):
        topic = log["topics"][0]
        words = decode(log["data"])
        self.counts[topic] += 1
        if topic == SWAP:
            a0, a1, sqrt, liquidity, tick = words
            token, parts = self.swap(signed(a0), signed(a1), sqrt, signed(tick), liquidity)
            return ["swap", sqrt, self.tick, token, parts]
        if topic in (MINT, BURN):
            lower, upper = (signed(int(x, 16)) for x in log["topics"][2:])
            amount = words[1] if topic == MINT else -words[0]
            self.change_position(lower, upper, amount)
        elif topic == SET_FEE:
            if words[:2] != self.protocol:
                raise ValueError("Old protocol fee disagrees with replay")
            self.protocol = words[2:]
        elif topic == FLASH:
            for token, amount in enumerate(words[2:]):
                self.credit_fee(token, amount, self.liquidity)
        elif topic == SYNC:
            self.reserves = words
            return ["v2", *self.reserves, self.supply]
        elif topic == TRANSFER:
            _, sender, recipient = log["topics"]
            self.supply += (int(sender == ZERO) - int(recipient == ZERO)) * words[0]
            if self.supply <= 0:
                raise ValueError("Invalid V2 LP token supply")
        else:
            raise ValueError(f"Unexpected topic {topic}")
        return None

    def checkpoint(self, expected):
        self.verify_ticks()
        actual = {
            "sqrt_price": self.sqrt, "tick": self.tick, "liquidity": self.liquidity,
            "protocol": self.protocol, "growth": self.growth, "reserves": self.reserves, "supply": self.supply,
        }
        differences = {k: (v, expected[k]) for k, v in actual.items() if expected[k] != v}
        if differences:
            raise ValueError(f"Archive checkpoint at block {expected['block']} disagrees: {differences}")


def assert_digest(path, expected):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return digest


def replay(raw, processed):
    manifest = read_json(raw / "manifest.json")
    for filename, digest in manifest["metadata"].items():
        assert_digest(raw / filename, digest)
    meta = read_json(raw / "boundaries.json")
    checks = [(state["block"], day, state) for day, state in sorted(read_json(raw / "checkpoints.json").items())]
    initial = read_json(raw / "initial.json.gz")
    state = PoolReplay(initial)
    warmup, end = min(meta["limits"]), max(meta["limits"])
    begin = meta["limits"][warmup]["first"]["block"]
    stop = meta["limits"][end]["first"]["block"]
    if initial["block"] != begin - 1:
        raise ValueError("Initial state must precede the first acquired block")
    processed.mkdir(parents=True, exist_ok=True)
    file = processed / "events.jsonl.gz"
    rolling = begin
    next_check = 0
    written = 0
    previous_order = begin - 1, -1, -1
    previous_timestamp = -1
    previous_hash = None
    with NamedTemporaryFile(dir=processed, delete=False) as handle:
        temp = Path(handle.name)
        try:
            with gzip.GzipFile(filename="", fileobj=handle, mode="wb", compresslevel=3, mtime=0) as out:
                for part in manifest["parts"]:
                    if part["left"] != rolling or part["right"] < rolling:
                        raise ValueError(f"Block coverage gap/overlap at {rolling}")
                    rolling = part["right"] + 1
                    path = raw / part["file"]
                    assert_digest(path, part["sha256"])
                    page = read_json(path)
                    logs = page["logs"]
                    if (page["left"], page["right"], len(logs)) != (part["left"], part["right"], part["count"]):
                        raise ValueError(f"Cached range differs from manifest: {path.name}")
                    for log in logs:
                        key = order(log)
                        block = key[0]
                        timestamp = int(log["blockTimestamp"], 16)
                        same_block = block == previous_order[0]
                        if (not part["left"] <= block <= part["right"] or key <= previous_order or
                                (same_block and (timestamp != previous_timestamp or log["blockHash"] != previous_hash)) or
                                (not same_block and timestamp <= previous_timestamp)):
                            raise ValueError(f"Non-canonical log ordering or timestamp at {key}")
                        while next_check < len(checks) and checks[next_check][0] < block:
                            _, day, expected = checks[next_check]
                            state.checkpoint(expected)
                            print(f"{day}: archival state and fee-growth counters agree", flush=True)
                            next_check += 1
                        previous_order, previous_timestamp, previous_hash = key, timestamp, log["blockHash"]
                        try:
                            result = state.event(log)
                        except ValueError as exc:
                            raise ValueError(f"{key} ({log['transactionHash']}): {exc}") from exc
                        if result is not None:
                            row = [block, key[2], timestamp, *result]
                            out.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")
                            written += 1
                while next_check < len(checks):
                    _, day, expected = checks[next_check]
                    state.checkpoint(expected)
                    print(f"{day}: archival state and fee-growth counters agree", flush=True)
                    next_check += 1
                if rolling != stop:
                    raise ValueError(f"Block coverage stops at {rolling}, expected {stop}")
            handle.flush()
            temp.replace(file)
        finally:
            temp.unlink(missing_ok=True)
    summary = {"schema": 1, "raw_manifest_sha256": sha256((raw / "manifest.json").read_bytes()).hexdigest(),
               "events_sha256": sha256(file.read_bytes()).hexdigest(), "rows": written,
               "initial": {k: initial[k] for k in ("block", "sqrt_price", "tick", "reserves", "supply")},
               "checkpoints": [day for _, day, _ in checks], "limits": meta["limits"],
               "counts": {name: state.counts[topic] for name, topic in
                          (("swap", SWAP), ("mint", MINT), ("burn", BURN), ("protocol", SET_FEE),
                           ("flash", FLASH), ("v2_sync", SYNC), ("v2_supply", TRANSFER))}}
    store_json(processed / "verified.json", summary)
    print(summary["counts"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ethereum"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/ethereum"))
    args = parser.parse_args()
    replay(args.raw, args.out)


if __name__ == "__main__":
    main()
