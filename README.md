# Making Markets After Dark

**A C++ order book and market-making backtester for the new overnight US stock session.**

On December 6, 2026, Nasdaq began trading US stocks overnight (9 pm–4 am ET). I'm studying whether
a market maker could make money in that session, and whether machine learning and scheduled news
can help it avoid informed traders.

> **Status:** this repository currently has the code only. The paper and results will be added when
> the study is finished, planned for early 2027. No market data or results from it are included here.

## What it does
- **Order book and replay engine (C++20):** rebuilds each stock's full limit order book from
  order-by-order messages, with first-in-first-out queues at every price.
- **Backtester (C++):** simulated orders join the back of the real queue and fill only when real
  trades use up the shares ahead of them. A price touching the quote doesn't count as a fill. It
  models order and cancel delays, fees and rebates, position limits and closing out at the end.
- **Strategies:** fixed quotes at the best price, inventory-aware quotes (Avellaneda-Stoikov), a
  machine learning filter that pulls risky quotes, and pauses around scheduled events or futures jumps.
- **Machine learning (scikit-learn):** predicts whether an incoming trade will move the price against
  the market maker. The model is trained in Python and scored inside the C++ backtester.
- **Python bindings (pybind11):** run the C++ engine from Python, with several sessions in parallel.

## Try it without market data
The demo runs on randomly generated orders, so you don't need a data license.

```bash
pip3 install -r requirements.txt cmake
cmake -S cpp -B build && cmake --build build -j
ctest --test-dir build --output-on-failure     # C++ tests
python3 python/tests/test_bindings.py          # Python tests
python3 examples/synthetic_demo.py             # two strategies on a made-up session
```

The demo's profit and loss only shows that the engine works. It says nothing about real markets.

## Use it from Python
```python
import sys; sys.path.insert(0, "build/python")
import omm

book = omm.OrderBook()
book.add(1, "B", 100.00, 300)
book.add(2, "B", 100.00, 200)
book.shares_ahead(2)      # 300 shares are ahead in the queue

result = omm.backtest("session.mbo", "session.symbols.csv", ["DEMO"],
                      strategy="inventory", gamma=0.1, k=150, latency_ms=1)
```

## How the study is set up
- **Training and test nights are separate.** Settings are chosen on the training nights using a rule
  fixed in advance, then run once on the test nights.
- **Models are tested on later nights,** never on randomly chosen rows, so they can't see the future.
- **Scheduled events are compared with other round times** (`:00` and `:30`), because many trading
  algorithms run on the clock.
- **Python and C++ share the same features,** and a check confirms that both give the same score.

## Limits
- The backtester doesn't model how other traders would react to its orders, so orders are kept small.
- Queue position after canceling and re-quoting is approximate.
- Strategy settings in the code are defaults, not tuned values.

## Project layout
| Folder | Contents |
|---|---|
| `cpp/` | Order book, replay engine, backtester, strategies, live features and tests |
| `python/` | Bindings, data converters, order book validation and the made-up session generator |
| `analysis/` | Baseline runs, strategy tuning, the machine learning model and event tests |
| `scripts/` | Data download scripts (they show the cost and ask before buying) |
| `examples/` | The demo |

## Running it on real data
The study uses licensed historical data from [Databento](https://databento.com), which isn't included.
With your own API key, `scripts/` downloads it, `python/convert_mbo.py` converts it and
`python/validate_all.py` checks the rebuilt order book. The scripts need a stock list at
`data/universe/overnight_ranking.csv` with a `ticker` column, most active first.

## License
Copyright (c) 2026 Ananya Sudan. All rights reserved. You're welcome to read the code and run it to
evaluate my work. Any other use needs my written permission. See [LICENSE](LICENSE).
