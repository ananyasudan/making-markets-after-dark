#pragma once
// Baseline market-making strategies.

#include <cmath>
#include <memory>
#include <string>

#include "omm/backtest.hpp"
#include "omm/features.hpp"

namespace omm {

// 1. Fixed symmetric quotes: join the best bid and best ask with a fixed size.
//    No inventory management beyond the backtester's hard position cap.
class JoinBest : public Strategy {
public:
    explicit JoinBest(std::uint32_t size) : size_(size) {}
    std::string name() const override { return "fixed"; }
    QuoteDecision decide(const MarketState& s) override {
        QuoteDecision d;
        if (s.best_bid && s.best_ask) {
            d.bid = Quote{s.best_bid->price, size_};
            d.ask = Quote{s.best_ask->price, size_};
        }
        return d;
    }

private:
    std::uint32_t size_;
};

// 2. Inventory-aware quotes, after Avellaneda & Stoikov (2008).
//    Reservation price  r = mid - q * gamma * sigma^2 * tau
//    Total spread       delta = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)
//    q = inventory in lots, sigma = mid volatility ($ per sqrt(second), EWMA estimate),
//    tau = seconds left in the session (capped so quotes don't blow up early in the night).
//    Quotes are rounded away from the mid to the tick, and are allowed to improve on the
//    best price only on the side that reduces inventory.
class AvellanedaStoikov : public Strategy {
public:
    struct Params {
        std::uint32_t size = 100;
        std::uint32_t lot = 100;        // inventory measured in lots of this many shares
        double gamma = 0.1;             // risk aversion
        double k = 150.0;               // order-arrival decay per $ of distance from mid
        double tau_cap_s = 1800.0;      // horizon cap, seconds
        double ewma_halflife_s = 60.0;  // volatility estimator half-life
        bool allow_improve = true;      // may the inventory-reducing side improve on the best price?
    };
    explicit AvellanedaStoikov(Params p) : p_(p) {}
    std::string name() const override { return p_.allow_improve ? "inventory" : "inventory_noimprove"; }

    QuoteDecision decide(const MarketState& s) override {
        QuoteDecision d;
        if (!s.best_bid || !s.best_ask) return d;
        const double mid = (to_dollars(s.best_bid->price) + to_dollars(s.best_ask->price)) / 2.0;
        update_vol(mid, s.ts);
        const double tau = std::min(p_.tau_cap_s, s.ts < s.end_ns ? (s.end_ns - s.ts) / 1e9 : 0.0);
        const double q = static_cast<double>(s.position) / p_.lot;
        const double var_tau = var_per_s_ * tau;
        const double r = mid - q * p_.gamma * var_tau;
        const double delta = p_.gamma * var_tau + (2.0 / p_.gamma) * std::log(1.0 + p_.gamma / p_.k);
        const double tick = to_dollars(s.tick);

        Price bid = static_cast<Price>(std::floor((r - delta / 2) / tick + 1e-9)) * s.tick;
        Price ask = static_cast<Price>(std::ceil((r + delta / 2) / tick - 1e-9)) * s.tick;
        // Only the inventory-reducing side may improve on the current best price (or neither,
        // if allow_improve is off: then inventory only pushes quotes back from the touch).
        if (s.position >= 0 || !p_.allow_improve) bid = std::min(bid, s.best_bid->price);
        if (s.position <= 0 || !p_.allow_improve) ask = std::max(ask, s.best_ask->price);
        if (bid > 0) d.bid = Quote{bid, p_.size};
        if (ask > 0) d.ask = Quote{ask, p_.size};
        return d;
    }

private:
    void update_vol(double mid, std::uint64_t ts) {
        if (last_ts_ != 0 && ts > last_ts_) {
            const double dt = (ts - last_ts_) / 1e9;
            const double inst_var = (mid - last_mid_) * (mid - last_mid_) / std::max(dt, 1e-3);
            const double w = 1.0 - std::exp(-dt * std::log(2.0) / p_.ewma_halflife_s);
            var_per_s_ = (1 - w) * var_per_s_ + w * inst_var;
        }
        last_mid_ = mid;
        last_ts_ = ts;
    }

    Params p_;
    double var_per_s_ = 0.0;
    double last_mid_ = 0.0;
    std::uint64_t last_ts_ = 0;
};

// 3. ML filter on top of any strategy: before each decision, score each side with the toxic-flow
//    model ("if an order hit this quote now, would it be toxic?") and pull the quote on a side
//    whose risk is at or above the threshold. Optionally never pull the side that reduces
//    inventory, so the filter can't leave the strategy stuck with a position.
class ToxicityFilter : public Strategy {
public:
    ToxicityFilter(std::unique_ptr<Strategy> base, const ToxicityModel* model, double threshold, bool keep_reducing)
        : base_(std::move(base)), model_(model), threshold_(threshold), keep_reducing_(keep_reducing) {}
    std::string name() const override { return base_->name() + "_ml"; }

    QuoteDecision decide(const MarketState& s) override {
        QuoteDecision d = base_->decide(s);
        if (!s.features || !model_) return d;
        if (d.bid && !(keep_reducing_ && s.position > 0)) {
            const double risk = model_->score(s.features->compute(s.instrument_id, s.ts, -1, s.book));
            if (risk >= threshold_) { d.bid.reset(); ++pulled_; }
        }
        if (d.ask && !(keep_reducing_ && s.position < 0)) {
            const double risk = model_->score(s.features->compute(s.instrument_id, s.ts, +1, s.book));
            if (risk >= threshold_) { d.ask.reset(); ++pulled_; }
        }
        ++decisions_;
        return d;
    }
    void on_fill(char side, Price px, std::uint32_t qty, std::uint64_t ts) override { base_->on_fill(side, px, qty, ts); }
    std::uint64_t pulled() const { return pulled_; }
    std::uint64_t decisions() const { return decisions_; }

private:
    std::unique_ptr<Strategy> base_;
    const ToxicityModel* model_;
    double threshold_;
    bool keep_reducing_;
    std::uint64_t pulled_ = 0, decisions_ = 0;
};

}  // namespace omm
