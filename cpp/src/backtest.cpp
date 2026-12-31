#include "omm/backtest.hpp"

#include <algorithm>
#include <cmath>

namespace omm {

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}

void Backtester::add(std::uint32_t instrument_id, std::unique_ptr<Strategy> strategy) {
    Inst& in = insts_[instrument_id];
    in.strategy = std::move(strategy);
    in.res.instrument_id = instrument_id;
    in.res.markout_pnl.assign(cfg_.markout_ns.size(), 0.0);
}

double Backtester::mid_of(std::uint32_t id) const {
    const OrderBook* b = market_.find(id);
    if (!b) return kNaN;
    auto bid = b->best_bid();
    auto ask = b->best_ask();
    if (!bid || !ask) return kNaN;
    return (to_dollars(bid->price) + to_dollars(ask->price)) / 2.0;
}

void Backtester::on_message(const MboRecord& m) {
    const bool snapshot = (m.flags & flag::kSnapshot) != 0;
    if (!snapshot) {
        now_ = std::max(now_, m.ts_event);
        advance_time(now_);
        update_pause(now_);
    }
    auto it = insts_.find(m.instrument_id);
    const bool ours = it != insts_.end();
    if (ours && !snapshot) check_fills(it->second, m);  // before the book changes
    if (tracker_) tracker_->before(m);
    const OrderBook& touched = market_.apply(m);
    if (tracker_) tracker_->after(m, touched);
    if (ours) update_queues(it->second, m);

    if (ours && !snapshot && (m.flags & flag::kLast)) {
        Inst& in = it->second;
        const OrderBook* book = market_.find(m.instrument_id);
        auto b = book->best_bid();
        auto a = book->best_ask();
        auto same = [](const std::optional<LevelView>& x, const std::optional<LevelView>& y) {
            return x.has_value() == y.has_value() && (!x || x->price == y->price);
        };
        if (!same(b, in.last_bid) || !same(a, in.last_ask)) in.dirty = true;
        in.last_bid = b;
        in.last_ask = a;
        if (in.dirty && !paused_ && now_ >= cfg_.start_ns && now_ < cfg_.end_ns && !in.flattened) {
            decide(m.instrument_id, in, now_);
        }
    }
}

bool Backtester::in_pause_window(std::uint64_t now) const {
    for (const auto& [a, b] : cfg_.pause_windows)
        if (now >= a && now < b) return true;
    return false;
}

void Backtester::cancel_all(Inst& in, std::uint64_t now) {
    for (SimOrder& o : in.orders) {
        if (o.done || o.cancel_at != std::numeric_limits<std::uint64_t>::max()) continue;
        o.cancel_at = now + cfg_.cancel_latency_ns;  // can still fill until the cancel lands
        in.res.cancels_sent += 1;
    }
}

void Backtester::update_pause(std::uint64_t now) {
    const bool window = in_pause_window(now);
    if (window && !in_window_) pstats_.scheduled += 1;
    in_window_ = window;
    const bool should = window || now < fut_paused_until_;
    const bool quoting = now >= cfg_.start_ns && now < cfg_.end_ns;
    if (should && !paused_) {
        paused_ = true;
        paused_since_ = now;
        for (auto& [id, in] : insts_) cancel_all(in, now);
    } else if (!should && paused_) {
        paused_ = false;
        if (quoting) pstats_.paused_seconds += (now - std::max(paused_since_, cfg_.start_ns)) / 1e9;
        // Resume right away rather than waiting for each stock's next quote change.
        for (auto& [id, in] : insts_) {
            in.dirty = true;
            if (quoting && !in.flattened && market_.find(id)) decide(id, in, now);
        }
    }
}

void Backtester::on_futures(std::uint64_t seen_ts, double mid) {
    if (seen_ts > now_) {
        now_ = seen_ts;
        advance_time(now_);
    }
    if (!(mid > 0)) return;
    fut_.emplace_back(now_, mid);
    while (fut_.size() >= 2 && now_ - fut_[1].first >= cfg_.fut_window_ns) fut_.pop_front();
    if (cfg_.fut_jump_bps > 0 && now_ - fut_.front().first >= cfg_.fut_window_ns) {
        const double move = 1e4 * std::fabs(mid / fut_.front().second - 1.0);
        if (move >= cfg_.fut_jump_bps) {
            if (now_ >= fut_paused_until_ && now_ >= cfg_.start_ns && now_ < cfg_.end_ns) pstats_.futures += 1;
            fut_paused_until_ = std::max(fut_paused_until_, now_ + cfg_.fut_pause_ns);
        }
    }
    update_pause(now_);
}

void Backtester::advance_time(std::uint64_t now) {
    for (auto& [id, in] : insts_) {
        for (SimOrder& o : in.orders) {
            if (o.done) continue;
            if (!o.live && o.live_at <= now && o.cancel_at > o.live_at) {
                // Reaches the exchange: join the back of the queue at its price.
                o.live = true;
                if (const OrderBook* b = market_.find(id)) {
                    for (const auto& [oid, sz] : b->level_orders(o.side, o.price)) {
                        o.ahead[oid] = sz;
                        o.shares_ahead += sz;
                    }
                }
            }
            if (o.cancel_at <= now) o.done = true;
        }
        std::erase_if(in.orders, [](const SimOrder& o) { return o.done; });

        for (std::size_t i = 0; i < in.markouts.size();) {
            if (in.markouts[i].due <= now) {
                const PendingMarkout pm = in.markouts[i];
                Fill& f = fills_[pm.fill_index];
                const double mid = mid_of(id);
                f.mid_after[pm.horizon] = mid;
                if (!std::isnan(mid) && !std::isnan(f.mid) && f.maker) {
                    const double sign = f.side == 'B' ? 1.0 : -1.0;
                    in.res.markout_pnl[pm.horizon] += sign * (mid - f.mid) * f.qty;
                }
                in.markouts[i] = in.markouts.back();
                in.markouts.pop_back();
            } else {
                ++i;
            }
        }

        if (now >= cfg_.end_ns && !in.flattened) flatten(id, in, now);
    }
}

void Backtester::check_fills(Inst& in, const MboRecord& m) {
    if (in.flattened) return;
    for (SimOrder& o : in.orders) {
        if (!o.live || o.done) continue;
        const bool our_bid = o.side == Side::Bid;
        if (m.action == action::kFill && m.side == static_cast<char>(o.side)) {
            // A resting order on our side was executed at m.price.
            const bool through = our_bid ? m.price < o.price : m.price > o.price;
            const bool at_level = m.price == o.price;
            if (through) {
                fill(m.instrument_id, in, o, m.size, now_, 'T');
            } else if (at_level && !o.ahead.count(m.order_id) && o.shares_ahead == 0) {
                // The executed order is behind us and nothing is left ahead: FIFO says the
                // aggressor would have reached us first.
                fill(m.instrument_id, in, o, m.size, now_, 'L');
            }
        } else if (cfg_.cross_fills && m.action == action::kAdd) {
            // An incoming order priced through our quote would have traded against it.
            const bool crosses = our_bid ? (m.side == 'A' && m.price <= o.price)
                                         : (m.side == 'B' && m.price >= o.price);
            if (crosses) fill(m.instrument_id, in, o, m.size, now_, 'X');
        }
    }
}

void Backtester::update_queues(Inst& in, const MboRecord& m) {
    if (m.action == action::kClear) {
        for (SimOrder& o : in.orders) {
            o.ahead.clear();
            o.shares_ahead = 0;
        }
        return;
    }
    if (m.action != action::kCancel && m.action != action::kModify) return;
    for (SimOrder& o : in.orders) {
        auto it = o.ahead.find(m.order_id);
        if (it == o.ahead.end()) continue;
        if (m.action == action::kCancel) {
            const std::uint32_t dec = std::min(it->second, m.size);
            it->second -= dec;
            o.shares_ahead -= dec;
            if (it->second == 0) o.ahead.erase(it);
        } else {  // modify: price change or size increase loses priority (moves behind us)
            if (m.price != o.price || m.size > it->second) {
                o.shares_ahead -= it->second;
                o.ahead.erase(it);
            } else {
                o.shares_ahead -= (it->second - m.size);
                it->second = m.size;
            }
        }
    }
}

void Backtester::fill(std::uint32_t id, Inst& in, SimOrder& o, std::uint32_t qty, std::uint64_t now,
                      char reason) {
    qty = std::min(qty, o.remaining);
    const bool buy = o.side == Side::Bid;
    // Never exceed the inventory cap (the rest of the order is treated as cancelled).
    const std::int64_t room = buy ? cfg_.max_position - in.res.position : cfg_.max_position + in.res.position;
    if (room <= 0) {
        o.done = true;
        return;
    }
    qty = static_cast<std::uint32_t>(std::min<std::int64_t>(qty, room));
    if (qty == 0) return;

    const double px = to_dollars(o.price);
    const double mid = mid_of(id);
    InstrumentResult& r = in.res;
    r.position += buy ? qty : -static_cast<std::int64_t>(qty);
    r.max_abs_position = std::max(r.max_abs_position, std::abs(r.position));
    r.cash += buy ? -px * qty : px * qty;
    r.rebates += cfg_.maker_rebate * qty;
    r.maker_fills += 1;
    r.maker_shares += qty;
    (reason == 'L' ? r.shares_level : reason == 'T' ? r.shares_through : r.shares_cross) += qty;
    if (!std::isnan(mid)) r.spread_capture += (buy ? (mid - px) : (px - mid)) * qty;

    double risk = kNaN;
    if (scorer_ && tracker_ && tracker_->tracks(id)) {
        // Our bid filled = a seller hit it (dir -1); our ask filled = a buyer (dir +1).
        risk = scorer_->score(tracker_->compute(id, now, buy ? -1 : +1, market_.find(id)));
    }
    fills_.push_back({now, id, buy ? 'B' : 'S', o.price, qty, mid, true, reason, risk,
                      std::vector<double>(cfg_.markout_ns.size(), kNaN)});
    for (std::size_t h = 0; h < cfg_.markout_ns.size(); ++h) {
        in.markouts.push_back({fills_.size() - 1, h, now + cfg_.markout_ns[h]});
    }
    o.remaining -= qty;
    if (o.remaining == 0) o.done = true;
    in.dirty = true;
    in.strategy->on_fill(buy ? 'B' : 'S', o.price, qty, now);
}

void Backtester::decide(std::uint32_t id, Inst& in, std::uint64_t now) {
    in.dirty = false;
    const OrderBook* book = market_.find(id);
    MarketState s{id, now, book->best_bid(), book->best_ask(), in.res.position, cfg_.end_ns, cfg_.tick, book,
                  tracker_};
    QuoteDecision d = in.strategy->decide(s);

    // Keep quotes passive: never cross the current opposite best price.
    if (d.bid && s.best_ask) d.bid->price = std::min(d.bid->price, s.best_ask->price - cfg_.tick);
    if (d.ask && s.best_bid) d.ask->price = std::max(d.ask->price, s.best_bid->price + cfg_.tick);
    // Respect the inventory cap when sizing.
    auto cap = [&](std::optional<Quote>& q, std::int64_t room) {
        if (!q) return;
        if (room <= 0) { q.reset(); return; }
        q->size = static_cast<std::uint32_t>(std::min<std::int64_t>(q->size, room));
        if (q->size == 0) q.reset();
    };
    cap(d.bid, cfg_.max_position - in.res.position);
    cap(d.ask, cfg_.max_position + in.res.position);

    auto reconcile = [&](Side side, const std::optional<Quote>& want) {
        bool keep = false;
        for (SimOrder& o : in.orders) {
            if (o.side != side || o.done || o.cancel_at != std::numeric_limits<std::uint64_t>::max()) continue;
            if (want && !keep && o.price == want->price) {
                keep = true;  // same price: keep queue position (size changes ignored)
                continue;
            }
            o.cancel_at = now + cfg_.cancel_latency_ns;
            in.res.cancels_sent += 1;
        }
        if (want && !keep) {
            SimOrder o;
            o.side = side;
            o.price = want->price;
            o.remaining = want->size;
            o.live_at = now + cfg_.order_latency_ns;
            in.orders.push_back(std::move(o));
            in.res.orders_sent += 1;
        }
    };
    reconcile(Side::Bid, d.bid);
    reconcile(Side::Ask, d.ask);
}

void Backtester::flatten(std::uint32_t id, Inst& in, std::uint64_t now) {
    in.flattened = true;
    in.orders.clear();
    InstrumentResult& r = in.res;
    if (r.position == 0) return;
    const OrderBook* book = market_.find(id);
    std::optional<LevelView> lv = book ? (r.position > 0 ? book->best_bid() : book->best_ask()) : std::nullopt;
    double px;
    if (lv) {
        px = to_dollars(lv->price);  // cross the spread
    } else {
        px = mid_of(id);             // fallback; NaN if no book at all
        if (std::isnan(px)) px = 0.0;
    }
    const std::uint32_t qty = static_cast<std::uint32_t>(std::abs(r.position));
    const bool sell = r.position > 0;
    r.cash += sell ? px * qty : -px * qty;
    r.fees += cfg_.taker_fee * qty;
    r.taker_shares += qty;
    fills_.push_back({now, id, sell ? 'S' : 'B', static_cast<Price>(std::llround(px * kPriceScale)), qty,
                      mid_of(id), false, 'E', kNaN, std::vector<double>(cfg_.markout_ns.size(), kNaN)});
    r.position = 0;
}

void Backtester::finish() {
    if (paused_ && now_ > paused_since_ && now_ <= cfg_.end_ns)
        pstats_.paused_seconds += (now_ - std::max(paused_since_, cfg_.start_ns)) / 1e9;
    for (auto& [id, in] : insts_) {
        if (!in.flattened) flatten(id, in, now_);
    }
}

std::vector<InstrumentResult> Backtester::results() const {
    std::vector<InstrumentResult> out;
    for (const auto& [id, in] : insts_) out.push_back(in.res);
    return out;
}

}  // namespace omm
