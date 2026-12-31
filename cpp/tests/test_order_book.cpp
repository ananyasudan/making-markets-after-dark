// Unit tests for OrderBook. A tiny self-contained harness (no external test library),
// so the project builds anywhere with just a C++20 compiler and CMake.

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "omm/order_book.hpp"

using namespace omm;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

namespace {

constexpr Price px(double dollars) { return static_cast<Price>(dollars * kPriceScale + 0.5); }

MboRecord msg(char act, char side, std::uint64_t id, double price, std::uint32_t size,
              std::uint64_t ts = 0, std::uint8_t flags = flag::kLast) {
    MboRecord m{};
    m.ts_event = ts;
    m.order_id = id;
    m.price = px(price);
    m.size = size;
    m.instrument_id = 1;
    m.action = act;
    m.side = side;
    m.flags = flags;
    return m;
}

void test_add_builds_levels() {
    OrderBook b;
    b.apply(msg('A', 'B', 1, 100.00, 100));
    b.apply(msg('A', 'B', 2, 100.01, 50));
    b.apply(msg('A', 'B', 3, 100.01, 25));
    b.apply(msg('A', 'A', 4, 100.03, 70));
    b.apply(msg('A', 'A', 5, 100.02, 10));
    CHECK(b.best_bid()->price == px(100.01));
    CHECK(b.best_bid()->size == 75);
    CHECK(b.best_bid()->order_count == 2);
    CHECK(b.best_ask()->price == px(100.02));
    CHECK(b.level_count(Side::Bid) == 2);
    CHECK(b.level_count(Side::Ask) == 2);
    auto bids = b.depth(Side::Bid, 5);
    CHECK(bids.size() == 2 && bids[0].price == px(100.01) && bids[1].price == px(100.00));
    CHECK(!b.crossed_or_locked());
}

void test_partial_and_full_cancel() {
    OrderBook b;
    b.apply(msg('A', 'B', 1, 50.00, 100));
    b.apply(msg('C', 'B', 1, 50.00, 40));
    CHECK(b.best_bid()->size == 60);
    b.apply(msg('C', 'B', 1, 50.00, 60));
    CHECK(!b.best_bid().has_value());
    CHECK(b.order_count() == 0);
    CHECK(b.level_count(Side::Bid) == 0);  // empty level is removed
}

void test_trade_and_fill_do_not_change_book() {
    // Execution sequence in the data: T (aggressor) -> F (resting order) -> C (shares removed).
    OrderBook b;
    b.apply(msg('A', 'A', 7, 20.00, 100));
    b.apply(msg('T', 'B', 0, 20.00, 30, 0, 0));
    b.apply(msg('F', 'A', 7, 20.00, 30, 0, 0));
    CHECK(b.best_ask()->size == 100);  // unchanged until the cancel
    b.apply(msg('C', 'A', 7, 20.00, 30));
    CHECK(b.best_ask()->size == 70);
    CHECK(b.stats().trades == 1 && b.stats().fills == 1);
}

void test_queue_position_fifo() {
    OrderBook b;
    b.apply(msg('A', 'B', 1, 10.00, 100));
    b.apply(msg('A', 'B', 2, 10.00, 200));
    b.apply(msg('A', 'B', 3, 10.00, 300));
    CHECK(b.shares_ahead(1) == 0u);
    CHECK(b.shares_ahead(2) == 100u);
    CHECK(b.shares_ahead(3) == 300u);
    b.apply(msg('C', 'B', 1, 10.00, 100));  // order ahead leaves
    CHECK(b.shares_ahead(3) == 200u);
    CHECK(!b.shares_ahead(99).has_value());
}

void test_modify_priority_rules() {
    OrderBook b;
    b.apply(msg('A', 'B', 1, 10.00, 100));
    b.apply(msg('A', 'B', 2, 10.00, 100));
    // Size decrease keeps priority.
    b.apply(msg('M', 'B', 1, 10.00, 50));
    CHECK(b.shares_ahead(1) == 0u);
    CHECK(b.best_bid()->size == 150);
    // Size increase loses priority (moves behind order 2).
    b.apply(msg('M', 'B', 1, 10.00, 80));
    CHECK(b.shares_ahead(1) == 100u);
    CHECK(b.best_bid()->size == 180);
    // Price change moves the order to a new level.
    b.apply(msg('M', 'B', 2, 10.01, 100));
    CHECK(b.best_bid()->price == px(10.01));
    CHECK(b.depth(Side::Bid, 5).size() == 2);
    // Modify of an unknown order is treated as an add.
    b.apply(msg('M', 'A', 9, 10.05, 10));
    CHECK(b.best_ask()->price == px(10.05));
}

void test_clear_and_anomalies() {
    OrderBook b;
    b.apply(msg('A', 'B', 1, 10.00, 100));
    b.apply(msg('C', 'B', 42, 10.00, 5));    // unknown order
    CHECK(b.stats().unknown_order == 1);
    b.apply(msg('A', 'B', 1, 10.00, 100));   // duplicate id
    CHECK(b.stats().duplicate_add == 1);
    CHECK(b.best_bid()->size == 100);        // replaced, not doubled
    b.apply(msg('C', 'B', 1, 10.00, 500));   // more than resting
    CHECK(b.stats().oversized_cancel == 1);
    CHECK(b.order_count() == 0);
    b.apply(msg('A', 'A', 3, 11.00, 10));
    b.apply(msg('R', 'N', 0, 0.0, 0));
    CHECK(b.order_count() == 0 && !b.best_ask().has_value());
}

void test_crossed_detection() {
    OrderBook b;
    b.apply(msg('A', 'A', 1, 10.00, 100));
    b.apply(msg('A', 'B', 2, 10.00, 100));  // locked
    CHECK(b.crossed_or_locked());
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, std::function<void()>>> tests = {
        {"add builds levels", test_add_builds_levels},
        {"partial and full cancel", test_partial_and_full_cancel},
        {"trade and fill do not change book", test_trade_and_fill_do_not_change_book},
        {"queue position is FIFO", test_queue_position_fifo},
        {"modify priority rules", test_modify_priority_rules},
        {"clear and anomaly counters", test_clear_and_anomalies},
        {"crossed/locked detection", test_crossed_detection},
    };
    for (const auto& [name, fn] : tests) {
        const int before = g_failures;
        fn();
        std::printf("%s %s\n", g_failures == before ? "PASS" : "FAIL", name.c_str());
    }
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
