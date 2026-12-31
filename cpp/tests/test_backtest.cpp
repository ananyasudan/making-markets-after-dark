// Unit tests for the backtester's queue and fill model, on hand-built message streams.

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include <fstream>

#include "omm/backtest.hpp"
#include "omm/strategies.hpp"

using namespace omm;

static int g_failures = 0, g_checks = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_failures;                                                          \
            std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                          \
    } while (0)

namespace {

constexpr std::uint64_t kMs = 1'000'000;
Price px(double d) { return static_cast<Price>(std::llround(d * kPriceScale)); }

MboRecord msg(std::uint64_t ts, char act, char side, std::uint64_t id, double price, std::uint32_t size) {
    MboRecord m{};
    m.ts_event = ts;
    m.order_id = id;
    m.price = px(price);
    m.size = size;
    m.instrument_id = 1;
    m.action = act;
    m.side = side;
    m.flags = flag::kLast;
    return m;
}

// Quotes a fixed bid (and optionally ask) once, then keeps it.
class FixedOnce : public Strategy {
public:
    FixedOnce(double bid, double ask, std::uint32_t size) : bid_(bid), ask_(ask), size_(size) {}
    std::string name() const override { return "test"; }
    QuoteDecision decide(const MarketState&) override {
        QuoteDecision d;
        if (bid_ > 0) d.bid = Quote{px(bid_), size_};
        if (ask_ > 0) d.ask = Quote{px(ask_), size_};
        return d;
    }

private:
    double bid_, ask_;
    std::uint32_t size_;
};

BacktestConfig cfg() {
    BacktestConfig c;
    c.order_latency_ns = 1 * kMs;
    c.cancel_latency_ns = 1 * kMs;
    c.maker_rebate = 0.0;
    c.taker_fee = 0.0;
    c.max_position = 1000;
    c.start_ns = 3 * kMs;  // quoting starts once the seeded book is in place (decision at 3 ms)
    c.end_ns = 1'000'000 * kMs;
    return c;
}

// Real book: bids 10 x 100 (id 1), 10 x 200 (id 2); ask 10.01 x 100 (id 3).
void seed(Backtester& bt) {
    bt.on_message(msg(1 * kMs, 'A', 'B', 1, 10.00, 100));
    bt.on_message(msg(2 * kMs, 'A', 'B', 2, 10.00, 200));
    bt.on_message(msg(3 * kMs, 'A', 'A', 3, 10.01, 100));
}

void test_touch_is_not_a_fill() {
    Backtester bt(cfg());
    bt.add(1, std::make_unique<FixedOnce>(10.00, 0, 50));
    seed(bt);                                              // our bid decided at t=3ms
    bt.on_message(msg(5 * kMs, 'A', 'B', 4, 10.00, 300));  // joins behind us; makes us live
    // An execution against order 1 (ahead of us): we must NOT fill.
    bt.on_message(msg(6 * kMs, 'F', 'B', 1, 10.00, 100));
    bt.on_message(msg(6 * kMs, 'C', 'B', 1, 10.00, 100));
    CHECK(bt.fills().empty());
    // Execution against order 2 (still ahead): no fill.
    bt.on_message(msg(7 * kMs, 'F', 'B', 2, 10.00, 150));
    bt.on_message(msg(7 * kMs, 'C', 'B', 2, 10.00, 150));
    CHECK(bt.fills().empty());
    // Order 2 cancels its last 50: nothing ahead now. Next execution at our level hits order 4
    // (behind us) -> by FIFO it would have hit us first.
    bt.on_message(msg(8 * kMs, 'C', 'B', 2, 10.00, 50));
    bt.on_message(msg(9 * kMs, 'F', 'B', 4, 10.00, 80));
    CHECK(bt.fills().size() == 1);
    CHECK(bt.fills()[0].qty == 50);      // capped at our size
    CHECK(bt.fills()[0].side == 'B');
}

void test_latency_delays_joining() {
    Backtester bt(cfg());
    bt.add(1, std::make_unique<FixedOnce>(10.00, 0, 50));
    seed(bt);  // decision at 3ms, live at 4ms
    // At 3.5ms a sweep through 10.00 happens: our order isn't live yet -> no fill.
    bt.on_message(msg(3 * kMs + kMs / 2, 'F', 'B', 1, 9.99, 100));
    CHECK(bt.fills().empty());
}

void test_trade_through_fills() {
    Backtester bt(cfg());
    bt.add(1, std::make_unique<FixedOnce>(10.00, 0, 50));
    seed(bt);
    bt.on_message(msg(5 * kMs, 'A', 'B', 5, 9.99, 100));   // makes us live (queue: 300 ahead)
    bt.on_message(msg(6 * kMs, 'F', 'B', 5, 9.99, 100));   // executed BELOW our price
    CHECK(bt.fills().size() == 1);
}

void test_crossing_add_fills() {
    BacktestConfig c = cfg();
    c.cross_fills = true;  // optional rule (off by default)
    Backtester bt(c);
    bt.add(1, std::make_unique<FixedOnce>(0, 10.01, 40));  // our ask joins at 10.01 (100 ahead)
    seed(bt);
    bt.on_message(msg(5 * kMs, 'A', 'A', 6, 10.02, 10));
    bt.on_message(msg(6 * kMs, 'A', 'B', 7, 10.01, 25));   // a bid priced at our ask
    CHECK(bt.fills().size() == 1);
    CHECK(bt.fills()[0].qty == 25);
    CHECK(bt.fills()[0].side == 'S');
}

void test_crossing_add_off_by_default() {
    Backtester bt(cfg());
    bt.add(1, std::make_unique<FixedOnce>(0, 10.01, 40));
    seed(bt);
    bt.on_message(msg(5 * kMs, 'A', 'A', 6, 10.02, 10));
    bt.on_message(msg(6 * kMs, 'A', 'B', 7, 10.01, 25));   // crossing add, but no execution
    CHECK(bt.fills().empty());
}

void test_cancel_ahead_improves_queue_and_flatten() {
    BacktestConfig c = cfg();
    c.end_ns = 20 * kMs;
    c.taker_fee = 0.003;
    Backtester bt(c);
    bt.add(1, std::make_unique<FixedOnce>(10.00, 0, 100));
    seed(bt);
    bt.on_message(msg(5 * kMs, 'C', 'B', 1, 10.00, 100));  // ahead cancels
    bt.on_message(msg(5 * kMs, 'C', 'B', 2, 10.00, 200));  // ahead cancels: level empty except us
    bt.on_message(msg(6 * kMs, 'A', 'B', 8, 10.00, 100));  // joins behind us
    bt.on_message(msg(7 * kMs, 'F', 'B', 8, 10.00, 100));  // would hit us first
    CHECK(bt.fills().size() == 1 && bt.fills()[0].qty == 100);
    // Session end at 20ms: flatten 100 shares at the best bid (10.00 order 8 still rests? it was
    // filled in the data, but no cancel was sent, so it still shows) and pay the taker fee.
    bt.on_message(msg(25 * kMs, 'A', 'A', 9, 10.05, 10));
    auto r = bt.results().at(0);
    CHECK(r.position == 0);
    CHECK(r.taker_shares == 100);
    CHECK(std::fabs(r.fees - 0.3) < 1e-9);
    CHECK(std::fabs(r.pnl() - (-0.3)) < 1e-6);  // bought and sold at 10.00, minus fee
}

void test_position_cap() {
    BacktestConfig c = cfg();
    c.max_position = 30;
    Backtester bt(c);
    bt.add(1, std::make_unique<FixedOnce>(10.00, 0, 100));
    seed(bt);
    bt.on_message(msg(5 * kMs, 'F', 'B', 1, 9.99, 100));   // trade-through
    CHECK(bt.results().at(0).position == 30);
}

// A model file with zero weights: every score is sigmoid(intercept).
std::string write_model(double intercept) {
    const std::string path = "test_model_tmp.txt";
    std::ofstream f(path);
    f << "intercept " << intercept << "\n";
    for (const auto& n : ToxicityModel::feature_names()) f << n << " 0 0 1 0\n";
    return path;
}

void test_model_and_filter() {
    ToxicityModel m;
    std::string err;
    CHECK(m.load(write_model(0.0), &err));
    RawFeatures f{};
    CHECK(std::fabs(m.score(f) - 0.5) < 1e-12);
    CHECK(m.load(write_model(std::log(3.0)), &err));  // p = 0.75
    CHECK(std::fabs(m.score(f) - 0.75) < 1e-5);  // intercept written with 6 digits

    // With risk 0.75 >= threshold 0.7, the filter pulls both quotes; at 0.8 it keeps them.
    for (double thr : {0.7, 0.8}) {
        FeatureTracker tracker;
        tracker.track(1);
        Backtester bt(cfg());
        bt.set_tracker(&tracker);
        bt.add(1, std::make_unique<ToxicityFilter>(std::make_unique<FixedOnce>(10.00, 0, 50), &m, thr, false));
        seed(bt);
        bt.on_message(msg(5 * kMs, 'F', 'B', 1, 9.99, 100));  // trade-through would fill a resting bid
        if (thr < 0.75) CHECK(bt.fills().empty());
        else CHECK(bt.fills().size() == 1);
    }
    // A file the loader can't parse must be rejected, not half-loaded.
    {
        std::ofstream f("test_model_tmp.txt");
        f << "intercept np.float64(-0.05)\n";
    }
    CHECK(!m.load("test_model_tmp.txt", &err));
    std::remove("test_model_tmp.txt");
}

void test_pause_window() {
    // Pause from 10 ms to 20 ms. The resting bid (live at 4 ms) is cancelled at 10 ms (lands at
    // 11 ms); a trade-through at 15 ms must not fill it. After 20 ms quoting resumes.
    BacktestConfig c = cfg();
    c.pause_windows = {{10 * kMs, 20 * kMs}};
    Backtester bt(c);
    bt.add(1, std::make_unique<FixedOnce>(10.00, 0, 50));
    seed(bt);
    bt.on_message(msg(10 * kMs + kMs / 2, 'A', 'B', 20, 9.98, 10));  // enters the window
    CHECK(bt.paused());
    bt.on_message(msg(15 * kMs, 'F', 'B', 1, 9.99, 100));            // would have filled us
    CHECK(bt.fills().empty());
    bt.on_message(msg(21 * kMs, 'A', 'B', 21, 9.97, 10));            // leaves the window, re-quotes
    CHECK(!bt.paused());
    bt.on_message(msg(25 * kMs, 'F', 'B', 2, 9.99, 100));            // new quote live at 22 ms
    CHECK(bt.fills().size() == 1);
    CHECK(bt.pause_stats().scheduled == 1);
}

void test_futures_jump_pause() {
    BacktestConfig c = cfg();
    c.fut_jump_bps = 5;
    c.fut_window_ns = 10 * kMs;
    c.fut_pause_ns = 30 * kMs;
    Backtester bt(c);
    bt.add(1, std::make_unique<FixedOnce>(10.00, 0, 50));
    seed(bt);
    bt.on_futures(4 * kMs, 20000.0);
    bt.on_futures(10 * kMs, 20001.0);   // +0.5 bp: no pause
    CHECK(!bt.paused());
    bt.on_futures(14 * kMs, 20012.0);   // +6 bp vs 10 ms earlier: pause until 44 ms
    CHECK(bt.paused());
    CHECK(bt.pause_stats().futures == 1);
    bt.on_message(msg(20 * kMs, 'F', 'B', 1, 9.99, 100));  // cancel landed at 15 ms: no fill
    CHECK(bt.fills().empty());
    bt.on_futures(30 * kMs, 20012.0);   // calm, but still inside the pause
    CHECK(bt.paused());
    bt.on_futures(45 * kMs, 20012.0);   // pause over: quotes come back
    CHECK(!bt.paused());
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"touch is not a fill (FIFO queue)", test_touch_is_not_a_fill},
        {"latency delays joining", test_latency_delays_joining},
        {"trade-through fills", test_trade_through_fills},
        {"crossing add fills (optional rule)", test_crossing_add_fills},
        {"crossing add ignored by default", test_crossing_add_off_by_default},
        {"cancel ahead improves queue; flatten at end", test_cancel_ahead_improves_queue_and_flatten},
        {"position cap", test_position_cap},
        {"toxicity model and ML filter", test_model_and_filter},
        {"scheduled pause window", test_pause_window},
        {"futures-jump pause", test_futures_jump_pause},
    };
    for (const auto& [name, fn] : tests) {
        const int before = g_failures;
        fn();
        std::printf("%s %s\n", g_failures == before ? "PASS" : "FAIL", name.c_str());
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
