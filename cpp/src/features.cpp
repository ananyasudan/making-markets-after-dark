#include "omm/features.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace omm {

namespace {
constexpr std::uint64_t kSec = 1'000'000'000ull;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}  // namespace

double FeatureTracker::State::mid() const {
    return bid > 0 && ask > 0 ? (to_dollars(bid) + to_dollars(ask)) / 2 : kNaN;
}

double FeatureTracker::mid(std::uint32_t id) const {
    auto it = st_.find(id);
    return it == st_.end() ? kNaN : it->second.mid();
}

double FeatureTracker::mid_at(const State& s, std::uint64_t t) {
    auto it = std::upper_bound(s.mids.begin(), s.mids.end(), t,
                               [](std::uint64_t v, const auto& p) { return v < p.first; });
    if (it == s.mids.begin()) return kNaN;
    return std::prev(it)->second;
}

double FeatureTracker::ret_bps(const State& s, std::uint64_t now, std::uint64_t window, double mid_now) {
    if (now < window) return kNaN;
    const double past = mid_at(s, now - window);
    return std::isnan(past) || std::isnan(mid_now) ? kNaN : 1e4 * (mid_now - past) / past;
}

void FeatureTracker::before(const MboRecord& m) {
    if (m.flags & flag::kSnapshot) return;
    if (m.action != action::kTrade || (m.side != 'A' && m.side != 'B')) return;
    auto it = st_.find(m.instrument_id);
    if (it == st_.end()) return;
    State& s = it->second;
    const int dir = m.side == 'B' ? 1 : -1;
    const std::uint64_t now = m.ts_event;
    s.trades.emplace_back(now, dir * static_cast<double>(m.size));
    while (!s.trades.empty() && now - s.trades.front().first > 60 * kSec) s.trades.pop_front();
    s.last_trade_ts = now;
    s.last_trade_dir = dir;
    s.cum_flow += dir * static_cast<double>(m.size);
    s.cum_count += 1;
    s.cum.emplace_back(now, s.cum_flow, s.cum_count);
    while (s.cum.size() >= 2 && now - std::get<0>(s.cum[1]) > 300 * kSec) s.cum.pop_front();
}

void FeatureTracker::after(const MboRecord& m, const OrderBook& book) {
    if ((m.flags & flag::kSnapshot) || !(m.flags & flag::kLast)) return;
    auto it = st_.find(m.instrument_id);
    if (it == st_.end()) return;
    State& s = it->second;
    const std::uint64_t now = m.ts_event;
    auto b = book.best_bid();
    auto a = book.best_ask();
    const Price nb = b ? b->price : 0, na = a ? a->price : 0;
    if (nb == s.bid && na == s.ask) return;
    const double old_mid = s.mid();
    s.bid = nb;
    s.ask = na;
    const double new_mid = s.mid();
    if (!std::isnan(new_mid)) {
        if (!std::isnan(old_mid) && old_mid > 0) {
            const double r = std::log(new_mid / old_mid);
            s.sqret.emplace_back(now, r * r);
            s.sqret_sum += r * r;
        }
        s.mids.emplace_back(now, new_mid);
    }
    s.bbo_changes.push_back(now);
    s.last_bbo_ts = now;
    // Keep 5 minutes of mids (plus one older) so 300 s lookbacks work.
    while (s.mids.size() >= 2 && now - s.mids[1].first > 300 * kSec) s.mids.pop_front();
    while (!s.sqret.empty() && now - s.sqret.front().first > 60 * kSec) {
        s.sqret_sum -= s.sqret.front().second;
        s.sqret.pop_front();
    }
    while (!s.bbo_changes.empty() && now - s.bbo_changes.front() > 10 * kSec) s.bbo_changes.pop_front();
}

RawFeatures FeatureTracker::compute(std::uint32_t id, std::uint64_t now, int dir, const OrderBook* book) const {
    RawFeatures r{};
    const State& s = st_.at(id);
    r.mid = s.mid();
    const bool two_sided = s.bid > 0 && s.ask > 0;
    r.spread_bps = two_sided ? 1e4 * (to_dollars(s.ask) - to_dollars(s.bid)) / r.mid : kNaN;
    r.spread_ticks = two_sided ? (to_dollars(s.ask) - to_dollars(s.bid)) / 0.01 : kNaN;

    const Side hit = dir > 0 ? Side::Ask : Side::Bid;
    const Side opp = dir > 0 ? Side::Bid : Side::Ask;
    double h1 = 0, o1 = 0, h5 = 0, o5 = 0;
    if (book) {
        auto hd = book->depth(hit, 5), od = book->depth(opp, 5);
        if (!hd.empty()) h1 = static_cast<double>(hd[0].size);
        if (!od.empty()) o1 = static_cast<double>(od[0].size);
        for (const auto& l : hd) h5 += static_cast<double>(l.size);
        for (const auto& l : od) o5 += static_cast<double>(l.size);
    }
    r.imb1 = h1 + o1 > 0 ? (o1 - h1) / (o1 + h1) : kNaN;  // + = thin on the side being hit
    r.imb5 = h5 + o5 > 0 ? (o5 - h5) / (o5 + h5) : kNaN;
    r.hit_queue = std::log1p(h1);
    r.opp_queue = std::log1p(o1);

    double f1 = 0, f10 = 0, f60 = 0, n10 = 0;
    for (auto it = s.trades.rbegin(); it != s.trades.rend(); ++it) {
        if (it->first > now) continue;
        const std::uint64_t age = now - it->first;
        if (age > 60 * kSec) break;
        f60 += it->second;
        if (age <= 10 * kSec) { f10 += it->second; n10 += 1; }
        if (age <= 1 * kSec) f1 += it->second;
    }
    r.flow1 = dir * f1;
    r.flow10 = dir * f10;
    r.flow60 = dir * f60;
    r.ntr10 = n10;
    r.ret1 = dir * ret_bps(s, now, 1 * kSec, r.mid);
    r.ret10 = dir * ret_bps(s, now, 10 * kSec, r.mid);
    r.ret60 = dir * ret_bps(s, now, 60 * kSec, r.mid);
    r.vol60 = 1e4 * std::sqrt(std::max(0.0, s.sqret_sum));
    double u1 = 0, u10 = 0;
    for (auto it = s.bbo_changes.rbegin(); it != s.bbo_changes.rend(); ++it) {
        if (now - *it > 10 * kSec) break;
        u10 += 1;
        if (now - *it <= kSec) u1 += 1;
    }
    r.upd1 = u1;
    r.upd10 = u10;
    r.since_bbo_ms = s.last_bbo_ts ? (now - s.last_bbo_ts) / 1e6 : kNaN;
    r.since_trade_ms = s.last_trade_ts ? (now - s.last_trade_ts) / 1e6 : kNaN;
    r.last_same_dir = s.last_trade_dir == 0 ? kNaN : (s.last_trade_dir == dir ? 1.0 : 0.0);
    auto rit = st_.find(ref_);
    if (rit != st_.end()) {
        const double rm = rit->second.mid();
        r.ref_ret10 = dir * ret_bps(rit->second, now, 10 * kSec, rm);
        r.ref_ret60 = dir * ret_bps(rit->second, now, 60 * kSec, rm);
    } else {
        r.ref_ret10 = r.ref_ret60 = kNaN;
    }

    // 5-minute windows. Flow = cumulative signed volume now minus at (now - 300 s).
    r.ret300 = dir * ret_bps(s, now, 300 * kSec, r.mid);
    r.ref_ret300 = rit != st_.end() ? dir * ret_bps(rit->second, now, 300 * kSec, rit->second.mid()) : kNaN;
    double flow_then = 0, count_then = 0, flow_now = 0, count_now = 0;
    if (!s.cum.empty()) {
        // Latest totals at or before `now`, and at or before now - 300 s.
        auto upto = [&](std::uint64_t t, double& f, double& c) {
            auto it = std::upper_bound(s.cum.begin(), s.cum.end(), t,
                                       [](std::uint64_t v, const auto& e) { return v < std::get<0>(e); });
            if (it == s.cum.begin()) { f = 0; c = 0; return false; }
            --it;
            f = std::get<1>(*it);
            c = std::get<2>(*it);
            return true;
        };
        upto(now, flow_now, count_now);
        // Fails only if no trade is older than 300 s (pruning always keeps one older record),
        // in which case the window holds every trade so far and the "then" totals are 0.
        upto(now >= 300 * kSec ? now - 300 * kSec : 0, flow_then, count_then);
    }
    r.flow300 = dir * (flow_now - flow_then);
    r.ntr300 = count_now - count_then;
    return r;
}

// ---- model ----

const std::vector<std::string>& ToxicityModel::feature_names() {
    static const std::vector<std::string> names = {
        "log_spread_bps", "spread_ticks_c", "imb1", "imb5", "hit_queue", "opp_queue",
        "s_flow1", "s_flow10", "s_flow60", "log_ntr10", "ret1", "ret10", "ret60", "log_vol60",
        "log_upd1", "log_upd10", "log_since_bbo", "log_since_trade", "last_same_dir",
        "ref_ret10", "ref_ret60", "log_price"};
    return names;
}

std::vector<double> ToxicityModel::transform(const RawFeatures& f) {
    auto slog = [](double x) { return std::isnan(x) ? x : (x > 0 ? 1.0 : x < 0 ? -1.0 : 0.0) * std::log1p(std::fabs(x)); };
    auto clip = [](double x, double lo, double hi) { return std::isnan(x) ? x : std::min(std::max(x, lo), hi); };
    auto l1p = [](double x) { return std::isnan(x) ? x : std::log1p(x); };
    return {
        std::isnan(f.spread_bps) ? kNaN : std::log(std::max(f.spread_bps, 1e-3)),
        std::isnan(f.spread_ticks) ? kNaN : std::min(f.spread_ticks, 20.0),
        f.imb1, f.imb5, f.hit_queue, f.opp_queue,
        slog(f.flow1), slog(f.flow10), slog(f.flow60), l1p(f.ntr10),
        clip(f.ret1, -50, 50), clip(f.ret10, -50, 50), clip(f.ret60, -50, 50), l1p(f.vol60),
        l1p(f.upd1), l1p(f.upd10), l1p(f.since_bbo_ms), l1p(f.since_trade_ms), f.last_same_dir,
        clip(f.ref_ret10, -50, 50), clip(f.ref_ret60, -50, 50),
        std::isnan(f.mid) ? kNaN : std::log(f.mid)};
}

bool ToxicityModel::load(const std::string& path, std::string* error) {
    std::ifstream in(path);
    if (!in) {
        if (error) *error = "cannot open " + path;
        return false;
    }
    std::string line, word;
    std::getline(in, line);
    {
        std::istringstream ss(line);
        if (!(ss >> word >> intercept_) || word != "intercept" || !std::isfinite(intercept_)) {
            if (error) *error = "first line must be: intercept <number>";
            return false;
        }
    }
    const auto& names = feature_names();
    median_.clear(); mean_.clear(); scale_.clear(); coef_.clear();
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (!std::getline(in, line)) {
            if (error) *error = "model file has too few features";
            return false;
        }
        std::istringstream ss(line);
        double med, mu, sc, c;
        if (!(ss >> word >> med >> mu >> sc >> c)) {
            if (error) *error = "cannot parse line " + std::to_string(i + 2) + ": " + line;
            return false;
        }
        if (word != names[i]) {
            if (error) *error = "feature " + std::to_string(i) + " is " + word + ", expected " + names[i];
            return false;
        }
        if (!std::isfinite(med) || !std::isfinite(mu) || !std::isfinite(c) || !(sc > 0)) {
            if (error) *error = "non-finite or zero-scale value for " + word;
            return false;
        }
        median_.push_back(med); mean_.push_back(mu); scale_.push_back(sc); coef_.push_back(c);
    }
    return true;
}

double ToxicityModel::score(const RawFeatures& f) const {
    const std::vector<double> x = transform(f);
    double z = intercept_;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double v = std::isfinite(x[i]) ? x[i] : median_[i];  // missing -> training median
        z += coef_[i] * (v - mean_[i]) / scale_[i];
    }
    return 1.0 / (1.0 + std::exp(-z));
}

}  // namespace omm
