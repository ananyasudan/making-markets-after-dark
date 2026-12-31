<p align="center">
  <img src="assets/header.svg" alt="Making Markets After Dark: a C++ order book and market-making backtester for the overnight US stock session" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-20-257de0" alt="C++20">
  <img src="https://img.shields.io/badge/Python-pybind11-257de0" alt="Python with pybind11">
  <img src="https://img.shields.io/badge/ML-scikit--learn-257de0" alt="Machine learning with scikit-learn">
  <img src="https://img.shields.io/badge/status-research%20in%20progress-f47230" alt="Status: research in progress">
</p>

<p align="center">
  <a href="#the-question">The question</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#try-it">Try it</a> ·
  <a href="#research-design">Research design</a> ·
  <a href="#project-layout">Project layout</a>
</p>

## The question
On December 6, 2026, Nasdaq began trading US stocks overnight, from 9 pm to 4 am ET. A market maker
earns the gap between the buying and selling price, but loses money when better-informed traders
pick off its quotes.

**Can a market maker make money overnight, and can machine learning and scheduled news help it avoid
informed traders?**

> [!NOTE]
> **This repository has the code only for now.** The paper and results will be added when the study is
> finished, planned for early 2027. No market data or results from it are included here.

## How it works
```mermaid
flowchart LR
    A["Order-by-order<br/>messages"] --> B["Order book<br/>(C++)"]
    B --> C["Live features<br/>(C++)"]
    C --> D["Toxicity model<br/>(trained in Python)"]
    B --> E["Strategy"]
    D --> E
    N["Scheduled events and<br/>futures jumps"] --> E
    E --> F["Queue-accurate<br/>backtester (C++)"]
    B --> F
    F --> G["Fills, inventory<br/>and P&L"]
```

### A quote being touched is not a fill
Many simple backtests fill an order as soon as the price reaches it. Here, each simulated order waits
its turn behind the real orders that were there first.

<p align="center">
  <img src="assets/queue.svg" alt="Our order joins the back of the queue and fills only after the shares ahead of it have traded" width="90%">
</p>

The backtester also models order and cancel delays, fees and rebates, position limits, and closing out
at the end of the session.

### Strategies
| Strategy | What it does |
|---|---|
| **Fixed quotes** | Quotes at the best buying and selling price |
| **Inventory-aware** | Shifts its quotes to reduce the position it's holding (Avellaneda-Stoikov) |
| **Machine learning filter** | Pulls a quote when the model says the next trade is likely to be informed |
| **Event pauses** | Steps back around scheduled events and sudden futures moves |

The filter and the pauses can be added to either of the first two strategies.

## Try it
The demo runs on randomly generated orders, so you don't need a data license.

```bash
pip3 install -r requirements.txt cmake
cmake -S cpp -B build && cmake --build build -j
python3 examples/synthetic_demo.py
```

<p align="center">
  <img src="assets/demo.png" alt="Simulated buys, sells and shares held over four minutes of randomly generated data" width="90%">
</p>

*Four minutes of the fixed-quote strategy, drawn by `examples/plot_demo.py`. The data is random, so
this shows that the engine works, not that the strategy makes money.*

<details>
<summary><b>Use the engine from Python</b></summary>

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

</details>

<details>
<summary><b>Run the tests</b></summary>

```bash
ctest --test-dir build --output-on-failure
python3 python/tests/test_bindings.py
```

The C++ tests cover the order book, queue position, delays, fills and position limits. The Python tests
also rebuild profit and loss from the individual fills and check that it matches.

</details>

<details>
<summary><b>Run it on real data</b></summary>

The study uses licensed historical data from [Databento](https://databento.com), which isn't included.
You'll need your own API key.

1. Add a stock list at `data/universe/overnight_ranking.csv` with a `ticker` column, most active first.
2. Download the data with the files in `scripts/`. They show the cost and ask before buying.
3. Convert it with `python/convert_mbo.py`.
4. Check the rebuilt order book with `python/validate_all.py`.

</details>

## Research design
- **Separate training and test nights.** Settings are chosen on the training nights using a rule fixed
  in advance, then run once on the test nights.
- **No looking ahead.** Models are tested on nights they weren't trained on, never on randomly chosen
  rows.
- **Fair comparisons for events.** Scheduled events are compared with other round times (`:00` and
  `:30`), because many trading algorithms run on the clock.
- **One set of features.** Training and backtesting use the same C++ feature code, and a check compares
  the C++ and Python model scores.

**Known limits:** the backtester doesn't model how other traders would react to its orders, and queue
position after canceling and re-quoting is approximate. Strategy settings in the code are defaults, not
tuned values.

## Project layout
```text
cpp/         order book, replay engine, backtester, strategies and tests
python/      bindings, data converters, validation and the random session generator
analysis/    baseline runs, strategy tuning, machine learning and event tests
scripts/     data download
examples/    the demo and its chart
assets/      images for this page
```

## License
Copyright (c) 2026 Ananya Sudan. All rights reserved. You're welcome to read the code and run it to
evaluate my work. Any other use needs my written permission. See [LICENSE](LICENSE).
