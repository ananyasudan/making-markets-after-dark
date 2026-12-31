"""Generate a made-up trading session in the engine's .mbo format.

No market data is used: orders arrive at random (a "zero-intelligence" book with limit orders,
cancels and market orders at fixed rates). It exists so the engine, tests and demo run without
a data license. Profits on it say nothing about real markets.

File layout: see cpp/include/omm/mbo_record.hpp and python/convert_mbo.py.
"""

import random
from collections import OrderedDict
from pathlib import Path

import numpy as np

MBO_DTYPE = np.dtype([
    ("ts_event", "<u8"), ("order_id", "<u8"), ("price", "<i8"), ("size", "<u4"),
    ("instrument_id", "<u4"), ("action", "u1"), ("side", "u1"), ("flags", "u1"), ("_pad", "V5"),
])
TICK = 10_000_000   # $0.01 in 1e-9 dollar units
LAST = 0x80         # last record of an exchange event
SESSION_START_NS = int(np.datetime64("2030-01-02T02:00:00", "ns").astype("int64"))


def generate(seed: int = 7, minutes: int = 60, events_per_s: float = 20.0, mid_ticks: int = 10_000) -> np.ndarray:
    rng = random.Random(seed)
    book = {"B": {}, "A": {}}  # price in ticks -> FIFO queue {order_id: size}
    where = {}                 # order_id -> (side, price)
    ids = []                   # ids for random cancels (may include finished orders)
    rows = []
    next_id = 1

    def emit(ts, oid, px, size, action, side, last=True):
        rows.append((ts, oid, px * TICK, size, 1, ord(action), ord(side), LAST if last else 0, b""))

    def best(side):
        return max(book["B"]) if side == "B" else min(book["A"])

    def add(ts, side, px, size):
        nonlocal next_id
        book[side].setdefault(px, OrderedDict())[next_id] = size
        where[next_id] = (side, px)
        ids.append(next_id)
        emit(ts, next_id, px, size, "A", side)
        next_id += 1

    def remove(oid):
        side, px = where.pop(oid)
        del book[side][px][oid]
        if not book[side][px]:
            del book[side][px]

    t = SESSION_START_NS
    for level in range(1, 11):
        for _ in range(3):
            add(t, "B", mid_ticks - level, 100 * rng.randint(1, 5))
            add(t, "A", mid_ticks + level, 100 * rng.randint(1, 5))

    end = t + minutes * 60 * 1_000_000_000
    while True:
        t += int(rng.expovariate(events_per_s) * 1e9) + 1
        if t >= end:
            break
        u, side = rng.random(), rng.choice("BA")
        if u < 0.46:  # limit order, 1 or more ticks away from the opposite best price
            distance = 1 + min(int(rng.expovariate(0.35)), 12)
            px = best("A") - distance if side == "B" else best("B") + distance
            add(t, side, px, 100 * rng.randint(1, 5))
        elif u < 0.86:  # cancel a random live order, always leaving some depth
            oid = None
            while oid not in where:
                i = rng.randrange(len(ids))
                ids[i], ids[-1] = ids[-1], ids[i]
                oid = ids.pop()
            side, px = where[oid]
            if len(book[side]) < 4:
                ids.append(oid)
                continue
            emit(t, oid, px, book[side][px][oid], "C", side)
            remove(oid)
        else:  # market order hitting `side`: trade, then fill + cancel for each resting order
            if len(book[side]) < 4:
                continue
            left = 100 * rng.randint(1, 6)
            aggressor = "A" if side == "B" else "B"
            px = best(side)
            queue = book[side][px]
            left = min(left, sum(queue.values()))
            emit(t, 0, px, left, "T", aggressor, last=False)
            while left > 0:
                oid, size = next(iter(queue.items()))
                qty = min(size, left)
                left -= qty
                emit(t, oid, px, qty, "F", side, last=False)
                emit(t, oid, px, qty, "C", side, last=left == 0)
                if qty == size:
                    remove(oid)
                else:
                    queue[oid] = size - qty
    return np.array(rows, dtype=MBO_DTYPE)


def write_session(folder: Path, **kwargs) -> tuple[Path, Path]:
    """Write <folder>/synthetic.mbo and synthetic.symbols.csv; returns both paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records = generate(**kwargs)
    mbo, symbols = folder / "synthetic.mbo", folder / "synthetic.symbols.csv"
    with open(mbo, "wb") as f:
        f.write(b"OMMMBO1\0")
        f.write(np.uint64(len(records)).tobytes())
        records.tofile(f)
    symbols.write_text("instrument_id,ticker\n1,DEMO\n")
    return mbo, symbols
