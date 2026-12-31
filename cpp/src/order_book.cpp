#include "omm/order_book.hpp"

namespace omm {

namespace {
Side to_side(char c) {
    switch (c) {
        case 'B': return Side::Bid;
        case 'A': return Side::Ask;
        default: return Side::None;
    }
}
}  // namespace

void OrderBook::apply(const MboRecord& m) {
    switch (m.action) {
        case action::kAdd: add(m); break;
        case action::kCancel: cancel(m); break;
        case action::kModify: modify(m); break;
        case action::kClear: clear(); ++stats_.clears; break;
        case action::kTrade: ++stats_.trades; break;
        case action::kFill: ++stats_.fills; break;
        default: break;  // unknown actions are ignored
    }
}

void OrderBook::clear() {
    bids_.clear();
    asks_.clear();
    orders_.clear();
}

// ---- message handlers -------------------------------------------------------------------

void OrderBook::add(const MboRecord& m) {
    ++stats_.adds;
    const Side side = to_side(m.side);
    if (side == Side::None || m.price == kUndefPrice) return;
    if (auto existing = orders_.find(m.order_id); existing != orders_.end()) {
        ++stats_.duplicate_add;  // keep going: replace the stale order
        remove_order(existing);
    }
    insert_order({m.order_id, m.price, m.size, side, m.ts_event});
}

void OrderBook::cancel(const MboRecord& m) {
    ++stats_.cancels;
    auto loc = orders_.find(m.order_id);
    if (loc == orders_.end()) {
        ++stats_.unknown_order;
        return;
    }
    Order& o = *loc->second.it;
    if (m.size >= o.size) {
        if (m.size > o.size) ++stats_.oversized_cancel;
        remove_order(loc);
        return;
    }
    // Partial cancel: the order shrinks but keeps its place in the queue.
    o.size -= m.size;
    find_level(o.side, o.price)->total_size -= m.size;
}

void OrderBook::modify(const MboRecord& m) {
    ++stats_.modifies;
    auto loc = orders_.find(m.order_id);
    if (loc == orders_.end()) {
        // Some feeds send a modify for an order first seen mid-stream; treat it as an add.
        add(m);
        --stats_.adds;
        return;
    }
    Order& o = *loc->second.it;
    const bool loses_priority = (m.price != o.price) || (m.size > o.size);
    if (loses_priority) {
        // Exchange rule: changing price or increasing size sends the order to the back.
        Order moved{o.id, m.price, m.size, o.side, m.ts_event};
        remove_order(loc);
        insert_order(moved);
    } else {
        // Size decrease keeps queue priority.
        find_level(o.side, o.price)->total_size -= (o.size - m.size);
        o.size = m.size;
    }
}

// ---- internals ---------------------------------------------------------------------------

void OrderBook::insert_order(const Order& o) {
    Level& level = get_or_create_level(o.side, o.price);
    level.queue.push_back(o);
    level.total_size += o.size;
    orders_[o.id] = Locator{o.side, o.price, std::prev(level.queue.end())};
}

void OrderBook::remove_order(std::unordered_map<std::uint64_t, Locator>::iterator loc) {
    const Locator l = loc->second;
    Level* level = find_level(l.side, l.price);
    level->total_size -= l.it->size;
    level->queue.erase(l.it);
    if (level->queue.empty()) erase_level(l.side, l.price);
    orders_.erase(loc);
}

Level* OrderBook::find_level(Side side, Price price) {
    if (side == Side::Bid) {
        auto it = bids_.find(price);
        return it == bids_.end() ? nullptr : &it->second;
    }
    auto it = asks_.find(price);
    return it == asks_.end() ? nullptr : &it->second;
}

const Level* OrderBook::find_level(Side side, Price price) const {
    return const_cast<OrderBook*>(this)->find_level(side, price);
}

Level& OrderBook::get_or_create_level(Side side, Price price) {
    Level& level = (side == Side::Bid) ? bids_[price] : asks_[price];
    level.price = price;
    return level;
}

void OrderBook::erase_level(Side side, Price price) {
    if (side == Side::Bid) {
        bids_.erase(price);
    } else {
        asks_.erase(price);
    }
}

// ---- queries -----------------------------------------------------------------------------

std::optional<LevelView> OrderBook::best_bid() const {
    if (bids_.empty()) return std::nullopt;
    return view_of(bids_.begin()->second);
}

std::optional<LevelView> OrderBook::best_ask() const {
    if (asks_.empty()) return std::nullopt;
    return view_of(asks_.begin()->second);
}

std::vector<LevelView> OrderBook::depth(Side side, std::size_t n) const {
    std::vector<LevelView> out;
    auto collect = [&](const auto& levels) {
        for (auto it = levels.begin(); it != levels.end() && out.size() < n; ++it) {
            out.push_back(view_of(it->second));
        }
    };
    if (side == Side::Bid) {
        collect(bids_);
    } else {
        collect(asks_);
    }
    return out;
}

std::optional<std::uint64_t> OrderBook::shares_ahead(std::uint64_t order_id) const {
    auto loc = orders_.find(order_id);
    if (loc == orders_.end()) return std::nullopt;
    const Level* level = find_level(loc->second.side, loc->second.price);
    std::uint64_t ahead = 0;
    for (auto it = level->queue.begin(); it != loc->second.it; ++it) ahead += it->size;
    return ahead;
}

std::vector<std::pair<std::uint64_t, std::uint32_t>> OrderBook::level_orders(Side side, Price price) const {
    std::vector<std::pair<std::uint64_t, std::uint32_t>> out;
    if (const Level* level = find_level(side, price)) {
        out.reserve(level->queue.size());
        for (const Order& o : level->queue) out.emplace_back(o.id, o.size);
    }
    return out;
}

bool OrderBook::crossed_or_locked() const {
    if (bids_.empty() || asks_.empty()) return false;
    return bids_.begin()->first >= asks_.begin()->first;
}

std::size_t OrderBook::level_count(Side side) const {
    return side == Side::Bid ? bids_.size() : asks_.size();
}

}  // namespace omm
