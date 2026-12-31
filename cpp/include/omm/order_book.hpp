#pragma once
// Limit order book for one instrument, rebuilt from market-by-order messages.
//
// Data structure choices (the classic design, chosen for these operations):
//   * Price levels: std::map keyed by price (bids sorted high->low, asks low->high).
//     Best bid/ask is begin() in O(1); inserting a new level is O(log L), and L (number of
//     levels) is small.
//   * Orders within a level: std::list in arrival order = time priority (FIFO), which is
//     what the exchange uses to decide who gets filled first.
//   * Order lookup: std::unordered_map from order_id to its level and list iterator, so
//     cancels and modifies (most messages) find their order in O(1) and erase it in O(1)
//     without scanning the level.

#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

#include "omm/mbo_record.hpp"

namespace omm {

enum class Side : char { Bid = 'B', Ask = 'A', None = 'N' };

struct Order {
    std::uint64_t id;
    Price price;
    std::uint32_t size;
    Side side;
    std::uint64_t ts_event;  // time it gained its current queue priority
};

struct Level {
    Price price = 0;
    std::uint64_t total_size = 0;
    std::list<Order> queue;  // front = oldest = first to be filled
};

// A read-only summary of one price level.
struct LevelView {
    Price price;
    std::uint64_t size;
    std::uint32_t order_count;
};

// Counters for data-quality checks. Non-zero anomaly counters mean the book and the
// message stream disagree (missing start state, data errors, or a bug).
struct BookStats {
    std::uint64_t adds = 0, cancels = 0, modifies = 0, clears = 0, trades = 0, fills = 0;
    std::uint64_t unknown_order = 0;      // cancel/fill for an order we don't have
    std::uint64_t duplicate_add = 0;      // add for an order id that already exists
    std::uint64_t oversized_cancel = 0;   // cancel for more shares than the order had
};

class OrderBook {
public:
    // Applies one message. Trades and fills are counted but do not change the book:
    // in this data an execution arrives as T (aggressor) -> F (resting order) -> C, and the
    // C removes the executed shares. Applying T/F as well would remove them twice.
    void apply(const MboRecord& m);

    void clear();

    std::optional<LevelView> best_bid() const;
    std::optional<LevelView> best_ask() const;
    // Top n levels on one side, best first.
    std::vector<LevelView> depth(Side side, std::size_t n) const;

    // Shares ahead of this order in its level's queue (its queue position), or nullopt if
    // the order is not in the book. This is what decides when a resting order gets filled.
    std::optional<std::uint64_t> shares_ahead(std::uint64_t order_id) const;

    // The orders resting at one price level, front of the queue first: (order id, size).
    std::vector<std::pair<std::uint64_t, std::uint32_t>> level_orders(Side side, Price price) const;

    // True if best bid >= best ask. A single venue's book should never be crossed or
    // locked after a complete event, so this is a correctness check.
    bool crossed_or_locked() const;

    std::size_t order_count() const { return orders_.size(); }
    std::size_t level_count(Side side) const;
    const BookStats& stats() const { return stats_; }

private:
    struct Locator {
        Side side;
        Price price;
        std::list<Order>::iterator it;
    };
    using BidLevels = std::map<Price, Level, std::greater<Price>>;
    using AskLevels = std::map<Price, Level, std::less<Price>>;

    void add(const MboRecord& m);
    void cancel(const MboRecord& m);
    void modify(const MboRecord& m);
    void insert_order(const Order& o);
    void remove_order(std::unordered_map<std::uint64_t, Locator>::iterator loc);
    Level* find_level(Side side, Price price);
    const Level* find_level(Side side, Price price) const;
    Level& get_or_create_level(Side side, Price price);
    void erase_level(Side side, Price price);

    BidLevels bids_;
    AskLevels asks_;
    std::unordered_map<std::uint64_t, Locator> orders_;
    BookStats stats_;
};

inline LevelView view_of(const Level& l) {
    return {l.price, l.total_size, static_cast<std::uint32_t>(l.queue.size())};
}

}  // namespace omm
