"""Run the C++ engine from Python on a made-up session (no market data needed).

    cmake -S cpp -B build && cmake --build build -j
    python3 examples/synthetic_demo.py

The orders are random, so the P&L only shows that the engine works. It is not a research result.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "build" / "python"), str(ROOT / "python")]
import omm  # noqa: E402
from synthetic import write_session  # noqa: E402

# 1. The order book, message by message.
book = omm.OrderBook()
book.add(1, "B", 100.00, 300)
book.add(2, "B", 100.00, 200)
book.add(3, "A", 100.05, 400)
print(book, "| shares ahead of order 2:", book.shares_ahead(2))

# 2. Two market makers on the same synthetic hour.
mbo, symbols = write_session(ROOT / "data" / "synthetic", seed=7, minutes=60)
rows = []
for strategy in ("fixed", "inventory"):
    res = omm.backtest(str(mbo), str(symbols), ["DEMO"], strategy=strategy,
                       start_utc="02:01", end_utc="02:55")
    rows.append(pd.DataFrame(res["summary"]).assign(strategy=res["strategy"]))
cols = ["strategy", "orders", "maker_fills", "maker_shares", "max_abs_pos", "spread_capture", "markout_10s", "pnl"]
print("\nSynthetic data only:")
print(pd.concat(rows)[cols].round(2).to_string(index=False))
