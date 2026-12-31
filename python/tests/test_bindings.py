"""Tests for the Python module `omm` (C++ engine via pybind11).

    cmake --build build && python3 python/tests/test_bindings.py      (or: pytest python/tests)

Backtest tests run on a randomly generated session (python/synthetic.py), so no market data
is needed.
"""

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "build" / "python"))
sys.path.insert(0, str(ROOT / "python"))
import omm  # noqa: E402
from synthetic import write_session  # noqa: E402


def test_order_book_queue_and_priority():
    b = omm.OrderBook()
    b.add(1, "B", 10.00, 100)
    b.add(2, "B", 10.00, 200)
    b.add(3, "B", 9.99, 50)
    b.add(4, "A", 10.02, 70)
    assert b.best_bid() == (10.00, 300, 2)
    assert b.best_ask() == (10.02, 70, 1)
    assert b.shares_ahead(2) == 100
    b.cancel(1, 40)                      # partial cancel keeps priority
    assert b.shares_ahead(2) == 60
    b.modify(1, "B", 10.00, 500)         # size increase loses priority: moves behind order 2
    assert b.shares_ahead(1) == 200
    assert b.depth("B", 2) == [(10.00, 700, 2), (9.99, 50, 1)]
    assert not b.crossed_or_locked()
    b.cancel(99, 10)                     # unknown order is counted, not a crash
    assert b.stats()["unknown_order"] == 1
    assert b.shares_ahead(99) is None


def test_bad_input_raises():
    for kwargs, msg in (({"strategy": "nope"}, "strategy"),):
        try:
            omm.backtest("any.mbo", "any.csv", ["QQQ"], **kwargs)
        except RuntimeError as e:
            assert msg in str(e)
        else:
            raise AssertionError("expected RuntimeError")
    try:
        omm.backtest("missing.mbo", "missing.csv", ["QQQ"])
    except RuntimeError as e:
        assert "cannot open" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def _synthetic_run(folder, **kwargs):
    mbo, symbols = write_session(Path(folder), seed=11, minutes=20)
    return omm.backtest(str(mbo), str(symbols), ["DEMO"], start_utc="02:01", end_utc="02:19",
                        with_fills=True, **kwargs)


def test_synthetic_backtest_accounting():
    with tempfile.TemporaryDirectory() as folder:
        res = _synthetic_run(folder)
        s, fills = res["summary"], res["fills"]
        assert s["maker_shares"][0] > 0
        assert s["max_abs_pos"][0] <= 500
        # Rebuild P&L from the fills: cash flows, plus rebates, minus fees. Position ends flat.
        position = cash = maker = taker = 0
        for side, price, qty, is_maker in zip(fills["side"], fills["price"], fills["qty"], fills["maker"]):
            sign = 1 if side == "B" else -1
            position += sign * qty
            cash -= sign * qty * price
            maker += qty * is_maker
            taker += qty * (not is_maker)
        assert position == 0
        assert math.isclose(s["rebates"][0], maker * 0.0020, abs_tol=1e-6)
        assert math.isclose(s["fees"][0], taker * 0.0030, abs_tol=1e-6)
        assert math.isclose(s["pnl"][0], cash + s["rebates"][0] - s["fees"][0], abs_tol=1e-4)


def test_synthetic_backtest_is_repeatable():
    with tempfile.TemporaryDirectory() as folder:
        for kwargs in ({}, dict(strategy="inventory"), dict(pause_events="21:10", pause_post_s=60)):
            a, b = _synthetic_run(folder, **kwargs), _synthetic_run(folder, **kwargs)
            assert a["summary"] == b["summary"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
