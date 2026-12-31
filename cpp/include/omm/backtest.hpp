#pragma once
// Market-making backtester: simulated orders live inside the real, replayed order book.
//
// Fill model (a quote being touched is NOT a fill):
//   * When a simulated order reaches the exchange it joins the BACK of the queue at its
//     price. We record exactly which real orders are ahead of it (by order id).
//   * Its queue position improves only when those specific orders cancel or are executed.
//   * It fills when (a) a real execution at its price hits an order that is behind it once
//     nothing is left ahead, or (b) a real execution happens at a worse price (the aggressor
//     swept through our level). Both require a REAL execution.
//   * Optional (c), off by default: a real incoming order priced through our quote counts as
//     trading with us. This is optimistic: many such orders are post-only and would have been
//     repriced or rejected rather than trade against a resting quote.
//   * Latency: new orders become live after order_latency_ns; cancels take effect after
//     cancel_latency_ns, and the order can still fill while the cancel is in flight.
// Known simplification: our orders do not change the real market (no market impact), so
// quote sizes should stay small relative to displayed depth.

#include <cstdint>
#include <deque>
#include <utility>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "omm/features.hpp"
#include "omm/market.hpp"

namespace omm {

constexpr std::uint64_t kNsPerSec = 1'000'000'000ull;

struct BacktestConfig {
    std::uint64_t order_latency_ns = 1'000'000;   // 1 ms to reach the exchange
    std::uint64_t cancel_latency_ns = 1'000'000;  // 1 ms for a cancel to take effect
    double maker_rebate = 0.0020;                 // $/share received for adding liquidity
    double taker_fee = 0.0030;                    // $/share paid for removing liquidity
    std::int64_t max_position = 500;              // absolute inventory cap, shares
    std::uint64_t start_ns = 0;                   // quoting window (UTC ns)
    std::uint64_t end_ns = std::numeric_limits<std::uint64_t>::max();  // stop and flatten
    Price tick = kPriceScale / 100;               // $0.01
    bool cross_fills = false;                     // enable fill rule (c), see above
    std::vector<std::uint64_t> markout_ns = {1 * kNsPerSec, 10 * kNsPerSec, 60 * kNsPerSec,
                                             300 * kNsPerSec};

    // Risk pauses (event-aware quoting). A layer above the strategy, like a real trading
    // system's pause switch: while paused, every quote is cancelled and none is sent.
    //  * pause_windows: fixed [start, end) times in UTC ns (e.g. around scheduled events)
    //  * futures jumps: if the index-futures mid moves >= fut_jump_bps within fut_window_ns,
    //    pause for fut_pause_ns. Futures updates are fed with on_futures() at the time they
    //    would be SEEN (exchange time + cross-venue delay), merged in time order.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pause_windows;
    double fut_jump_bps = 0;                        // 0 = futures pauses off
    std::uint64_t fut_window_ns = 10 * kNsPerSec;
    std::uint64_t fut_pause_ns = 30 * kNsPerSec;
};

struct PauseStats {
    std::uint64_t scheduled = 0, futures = 0;  // number of pauses started, by cause
    double paused_seconds = 0;                  // inside the quoting window
};

struct Quote {
    Price price;
    std::uint32_t size;
};

struct QuoteDecision {
    std::optional<Quote> bid, ask;
};

// What a strategy sees when it decides.
struct MarketState {
    std::uint32_t instrument_id;
    std::uint64_t ts;
    std::optional<LevelView> best_bid, best_ask;
    std::int64_t position;
    std::uint64_t end_ns;
    Price tick;
    const OrderBook* book;
    const FeatureTracker* features;  // live ML features (null unless a tracker is attached)
};

class Strategy {
public:
    virtual ~Strategy() = default;
    virtual std::string name() const = 0;
    virtual QuoteDecision decide(const MarketState& s) = 0;
    virtual void on_fill(char /*side*/, Price /*px*/, std::uint32_t /*qty*/, std::uint64_t /*ts*/) {}
};

struct Fill {
    std::uint64_t ts;
    std::uint32_t instrument_id;
    char side;          // 'B' we bought, 'S' we sold
    Price price;
    std::uint32_t qty;
    double mid;         // mid-price at fill time, dollars (NaN if one-sided book)
    bool maker;         // false for the end-of-session flatten
    char reason;        // 'L' at our level (FIFO), 'T' trade-through, 'X' crossing order, 'E' end flatten
    double risk;        // toxicity model score for the side hit, just before the fill (NaN if no model)
    std::vector<double> mid_after;  // mid at each markout horizon (NaN if unavailable)
};

struct InstrumentResult {
    std::uint32_t instrument_id = 0;
    std::uint64_t orders_sent = 0, cancels_sent = 0, maker_fills = 0;
    std::uint64_t maker_shares = 0, taker_shares = 0;
    std::uint64_t shares_level = 0, shares_through = 0, shares_cross = 0;  // by fill reason
    std::int64_t position = 0, max_abs_position = 0;
    double cash = 0.0, rebates = 0.0, fees = 0.0;
    double spread_capture = 0.0;          // sum over maker fills of (mid - price) * signed qty
    std::vector<double> markout_pnl;      // per horizon: sum of (mid_after - mid) * signed qty
    double pnl() const { return cash + rebates - fees; }  // valid after flatten (position 0)
};

class Backtester {
public:
    Backtester(BacktestConfig cfg) : cfg_(std::move(cfg)) {}

    // Simulate a strategy on this instrument (call before replaying).
    void add(std::uint32_t instrument_id, std::unique_ptr<Strategy> strategy);

    // Attach live features for ML strategies (must outlive the backtester).
    void set_tracker(FeatureTracker* t) { tracker_ = t; }
    // Optionally score every fill with this model (diagnostics; needs a tracker).
    void set_fill_scorer(const ToxicityModel* m) { scorer_ = m; }

    // Feed every market message in order.
    void on_message(const MboRecord& m);

    // Feed an index-futures mid at the time it is seen (merged in time order with messages).
    void on_futures(std::uint64_t seen_ts, double mid);
    const PauseStats& pause_stats() const { return pstats_; }
    bool paused() const { return paused_; }

    // Call after the last message: cancels everything and flattens remaining inventory.
    void finish();

    const std::vector<Fill>& fills() const { return fills_; }
    std::vector<InstrumentResult> results() const;
    const Market& market() const { return market_; }

private:
    struct SimOrder {
        Side side;
        Price price;
        std::uint32_t remaining;
        std::uint64_t live_at;
        std::uint64_t cancel_at = std::numeric_limits<std::uint64_t>::max();
        bool live = false;
        bool done = false;
        std::unordered_map<std::uint64_t, std::uint32_t> ahead;  // real order id -> shares
        std::uint64_t shares_ahead = 0;
    };
    struct PendingMarkout {
        std::size_t fill_index;
        std::size_t horizon;
        std::uint64_t due;
    };
    struct Inst {
        std::unique_ptr<Strategy> strategy;
        std::vector<SimOrder> orders;
        std::vector<PendingMarkout> markouts;
        InstrumentResult res;
        bool flattened = false;
        std::optional<LevelView> last_bid, last_ask;
        bool dirty = true;  // re-decide at next event (after a fill or a book change)
    };

    void advance_time(std::uint64_t now);
    void check_fills(Inst& in, const MboRecord& m);
    void update_queues(Inst& in, const MboRecord& m);
    void decide(std::uint32_t id, Inst& in, std::uint64_t now);
    void fill(std::uint32_t id, Inst& in, SimOrder& o, std::uint32_t qty, std::uint64_t now, char reason);
    void flatten(std::uint32_t id, Inst& in, std::uint64_t now);
    double mid_of(std::uint32_t id) const;
    void update_pause(std::uint64_t now);
    bool in_pause_window(std::uint64_t now) const;
    void cancel_all(Inst& in, std::uint64_t now);

    BacktestConfig cfg_;
    Market market_;
    std::unordered_map<std::uint32_t, Inst> insts_;
    std::vector<Fill> fills_;
    std::uint64_t now_ = 0;
    FeatureTracker* tracker_ = nullptr;
    const ToxicityModel* scorer_ = nullptr;

    std::deque<std::pair<std::uint64_t, double>> fut_;  // (seen ts, mid), ~fut_window_ns
    std::uint64_t fut_paused_until_ = 0;
    bool paused_ = false, in_window_ = false;
    std::uint64_t paused_since_ = 0;
    PauseStats pstats_;
};

}  // namespace omm
