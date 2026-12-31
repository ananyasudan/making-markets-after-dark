#pragma once
// All order books for one venue, keyed by instrument id. Routes each message to its book.

#include <cstdint>
#include <unordered_map>

#include "omm/order_book.hpp"

namespace omm {

class Market {
public:
    // Applies a message and returns the book it touched.
    OrderBook& apply(const MboRecord& m) {
        OrderBook& book = books_[m.instrument_id];
        book.apply(m);
        return book;
    }

    const OrderBook* find(std::uint32_t instrument_id) const {
        auto it = books_.find(instrument_id);
        return it == books_.end() ? nullptr : &it->second;
    }

    const std::unordered_map<std::uint32_t, OrderBook>& books() const { return books_; }

private:
    std::unordered_map<std::uint32_t, OrderBook> books_;
};

}  // namespace omm
