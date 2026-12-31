#pragma once
// Live features for toxic-flow prediction, shared by the dataset builder (tools/features.cpp)
// and the backtester's ML strategy, so training and trading use the exact same numbers.
//
// Call order for every message of a tracked instrument:
//     tracker.before(m);  market.apply(m);  tracker.after(m, book);
// compute() describes the state at time `now` for a hypothetical incoming order in direction
// `dir` (+1 = buyer hitting the ask, -1 = seller hitting the bid). It never looks ahead.

#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "omm/order_book.hpp"

namespace omm {

struct RawFeatures {
    double mid, spread_bps, spread_ticks, imb1, imb5, hit_queue, opp_queue;
    double flow1, flow10, flow60, ntr10, ret1, ret10, ret60, vol60;
    double upd1, upd10, since_bbo_ms, since_trade_ms, last_same_dir;
    double ref_ret10, ref_ret60;
    // Longer lookbacks for 1-5 minute direction forecasts (not used by the toxicity model).
    double ret300, flow300, ntr300, ref_ret300;
};

class FeatureTracker {
public:
    void track(std::uint32_t id) { st_[id]; }
    void set_ref(std::uint32_t id) { ref_ = id; track(id); }
    bool tracks(std::uint32_t id) const { return st_.count(id) != 0; }

    void before(const MboRecord& m);                       // records trades
    void after(const MboRecord& m, const OrderBook& book); // records BBO changes
    RawFeatures compute(std::uint32_t id, std::uint64_t now, int dir, const OrderBook* book) const;
    double mid(std::uint32_t id) const;

private:
    struct State {
        std::deque<std::pair<std::uint64_t, double>> mids;    // (ts, mid) at BBO changes
        std::deque<std::pair<std::uint64_t, double>> sqret;   // (ts, squared log return)
        double sqret_sum = 0;
        std::deque<std::uint64_t> bbo_changes;                // last 10 s
        std::deque<std::pair<std::uint64_t, double>> trades;  // (ts, signed size), last 60 s
        Price bid = 0, ask = 0;
        std::uint64_t last_bbo_ts = 0, last_trade_ts = 0;
        int last_trade_dir = 0;
        // Running totals of signed volume and trade count, for 5-minute windows by lookup.
        std::deque<std::tuple<std::uint64_t, double, double>> cum;  // (ts, cum flow, cum count)
        double cum_flow = 0, cum_count = 0;
        double mid() const;
    };
    static double mid_at(const State& s, std::uint64_t t);
    static double ret_bps(const State& s, std::uint64_t now, std::uint64_t window, double mid_now);

    std::unordered_map<std::uint32_t, State> st_;
    std::uint32_t ref_ = 0;
};

// Logistic-regression toxicity model exported from Python (analysis/ml_strategy.py).
// Applies the same transforms, median imputation and standardization as the sklearn pipeline.
class ToxicityModel {
public:
    bool load(const std::string& path, std::string* error = nullptr);
    double score(const RawFeatures& f) const;  // probability the trade is toxic
    static const std::vector<std::string>& feature_names();
    static std::vector<double> transform(const RawFeatures& f);

private:
    double intercept_ = 0;
    std::vector<double> median_, mean_, scale_, coef_;
};

}  // namespace omm
