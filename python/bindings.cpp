// Python bindings (pybind11) for the C++ engine: `import omm`.
//
//   omm.OrderBook()            the limit order book, driven message by message
//   omm.backtest(...)          one full backtest run (same code path as the backtest CLI);
//                              releases the GIL, so several runs can go in parallel threads
//
// Results come back as plain dicts of lists, ready for pandas.DataFrame(...).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "omm/order_book.hpp"
#include "omm/run.hpp"

namespace py = pybind11;
using namespace omm;

namespace {

Price to_price(double dollars) { return static_cast<Price>(std::llround(dollars * kPriceScale)); }

Side to_side(const std::string& s) {
    if (s == "B" || s == "bid" || s == "buy") return Side::Bid;
    if (s == "A" || s == "ask" || s == "sell") return Side::Ask;
    throw py::value_error("side must be 'B'/'bid' or 'A'/'ask', got '" + s + "'");
}

py::object level(const std::optional<LevelView>& l) {
    if (!l) return py::none();
    return py::make_tuple(to_dollars(l->price), l->size, l->order_count);
}

// A thin Python-facing wrapper: builds MBO messages from simple method calls.
class PyBook {
public:
    void add(std::uint64_t id, const std::string& side, double price, std::uint32_t size) {
        send(action::kAdd, id, to_side(side), to_price(price), size);
    }
    void cancel(std::uint64_t id, std::uint32_t size) {
        send(action::kCancel, id, Side::None, kUndefPrice, size);
    }
    void modify(std::uint64_t id, const std::string& side, double price, std::uint32_t size) {
        send(action::kModify, id, to_side(side), to_price(price), size);
    }
    void clear() { send(action::kClear, 0, Side::None, kUndefPrice, 0); }
    py::object best_bid() const { return level(book_.best_bid()); }
    py::object best_ask() const { return level(book_.best_ask()); }
    py::list depth(const std::string& side, std::size_t n) const {
        py::list out;
        for (const auto& l : book_.depth(to_side(side), n)) out.append(level(l));
        return out;
    }
    std::optional<std::uint64_t> shares_ahead(std::uint64_t id) const { return book_.shares_ahead(id); }
    std::size_t order_count() const { return book_.order_count(); }
    bool crossed_or_locked() const { return book_.crossed_or_locked(); }
    py::dict stats() const {
        const BookStats& s = book_.stats();
        py::dict d;
        d["adds"] = s.adds; d["cancels"] = s.cancels; d["modifies"] = s.modifies; d["clears"] = s.clears;
        d["unknown_order"] = s.unknown_order; d["duplicate_add"] = s.duplicate_add;
        d["oversized_cancel"] = s.oversized_cancel;
        return d;
    }
    std::string repr() const {
        auto f = [](const std::optional<LevelView>& l) {
            if (!l) return std::string("-");
            char buf[64];
            std::snprintf(buf, sizeof buf, "%u @ %.2f", static_cast<unsigned>(l->size), to_dollars(l->price));
            return std::string(buf);
        };
        return "<OrderBook " + std::to_string(book_.order_count()) + " orders | bid " + f(book_.best_bid()) +
               " | ask " + f(book_.best_ask()) + ">";
    }

private:
    void send(char act, std::uint64_t id, Side side, Price px, std::uint32_t size) {
        MboRecord m{};
        m.ts_event = ++clock_;
        m.order_id = id;
        m.price = px;
        m.size = size;
        m.instrument_id = 1;
        m.action = act;
        m.side = static_cast<char>(side);
        m.flags = flag::kLast;
        book_.apply(m);
    }
    OrderBook book_;
    std::uint64_t clock_ = 0;
};

py::dict summary_columns(const RunResult& r) {
    std::vector<std::string> ticker;
    std::vector<std::uint64_t> fills, shares, orders, cancels, flatten;
    std::vector<std::int64_t> max_pos;
    std::vector<double> pnl, pnl_nr, capture, rebates, fees, mk1, mk10, mk60, mk300;
    for (const InstrumentResult& x : r.results) {
        ticker.push_back(r.tickers.at(x.instrument_id));
        orders.push_back(x.orders_sent);
        cancels.push_back(x.cancels_sent);
        fills.push_back(x.maker_fills);
        shares.push_back(x.maker_shares);
        flatten.push_back(x.taker_shares);
        max_pos.push_back(x.max_abs_position);
        capture.push_back(x.spread_capture);
        mk1.push_back(x.markout_pnl.at(0));
        mk10.push_back(x.markout_pnl.at(1));
        mk60.push_back(x.markout_pnl.at(2));
        mk300.push_back(x.markout_pnl.at(3));
        rebates.push_back(x.rebates);
        fees.push_back(x.fees);
        pnl.push_back(x.pnl());
        pnl_nr.push_back(x.pnl() - x.rebates);
    }
    py::dict d;
    d["ticker"] = ticker; d["orders"] = orders; d["cancels"] = cancels; d["maker_fills"] = fills;
    d["maker_shares"] = shares; d["max_abs_pos"] = max_pos; d["spread_capture"] = capture;
    d["markout_1s"] = mk1; d["markout_10s"] = mk10; d["markout_60s"] = mk60; d["markout_300s"] = mk300;
    d["rebates"] = rebates; d["fees"] = fees; d["flatten_shares"] = flatten; d["pnl"] = pnl;
    d["pnl_no_rebate"] = pnl_nr;
    return d;
}

py::dict fill_columns(const RunResult& r) {
    std::vector<std::uint64_t> ts;
    std::vector<std::string> ticker, side, reason;
    std::vector<double> price, mid, risk, m1, m10, m60, m300;
    std::vector<std::uint32_t> qty;
    std::vector<bool> maker;
    for (const Fill& f : r.fills) {
        ts.push_back(f.ts);
        ticker.push_back(r.tickers.at(f.instrument_id));
        side.emplace_back(1, f.side);
        reason.emplace_back(1, f.reason);
        price.push_back(to_dollars(f.price));
        qty.push_back(f.qty);
        maker.push_back(f.maker);
        mid.push_back(f.mid);
        risk.push_back(f.risk);
        m1.push_back(f.mid_after.at(0));
        m10.push_back(f.mid_after.at(1));
        m60.push_back(f.mid_after.at(2));
        m300.push_back(f.mid_after.at(3));
    }
    py::dict d;
    d["ts_ns"] = ts; d["ticker"] = ticker; d["side"] = side; d["price"] = price; d["qty"] = qty;
    d["maker"] = maker; d["reason"] = reason; d["risk"] = risk; d["mid"] = mid;
    d["mid_1s"] = m1; d["mid_10s"] = m10; d["mid_60s"] = m60; d["mid_300s"] = m300;
    return d;
}

}  // namespace

PYBIND11_MODULE(omm, m) {
    m.doc() = "Overnight market-making engine: C++ order book and queue-accurate backtester.";
    m.attr("__version__") = "0.1.0";

    py::class_<PyBook>(m, "OrderBook", "Price-time priority limit order book (one instrument).")
        .def(py::init<>())
        .def("add", &PyBook::add, py::arg("order_id"), py::arg("side"), py::arg("price"), py::arg("size"),
             "Add a resting order (side 'B' or 'A', price in dollars).")
        .def("cancel", &PyBook::cancel, py::arg("order_id"), py::arg("size"),
             "Remove `size` shares from an order (partial cancels keep queue priority).")
        .def("modify", &PyBook::modify, py::arg("order_id"), py::arg("side"), py::arg("price"), py::arg("size"),
             "Change price/size. A new price or a larger size loses queue priority.")
        .def("clear", &PyBook::clear)
        .def("best_bid", &PyBook::best_bid, "(price, size, order_count) or None")
        .def("best_ask", &PyBook::best_ask, "(price, size, order_count) or None")
        .def("depth", &PyBook::depth, py::arg("side"), py::arg("levels") = 5)
        .def("shares_ahead", &PyBook::shares_ahead, py::arg("order_id"),
             "Shares queued ahead of this order at its price (None if unknown).")
        .def("crossed_or_locked", &PyBook::crossed_or_locked)
        .def_property_readonly("order_count", &PyBook::order_count)
        .def("stats", &PyBook::stats)
        .def("__repr__", &PyBook::repr);

    m.def(
        "backtest",
        [](const std::string& mbo, const std::string& symbols, const std::vector<std::string>& tickers,
           const std::string& strategy, std::uint32_t size, double latency_ms, double cancel_latency_ms,
           double maker_rebate, double taker_fee, std::int64_t max_position, const std::string& start_utc,
           const std::string& end_utc, double gamma, double k, bool no_improve, const std::string& model,
           double risk_threshold, bool keep_reducing, const std::string& pause_events, double pause_pre_s,
           double pause_post_s, const std::string& futures, double fut_jump_bps, double fut_window_s,
           double fut_pause_s, double fut_delay_ms, bool with_fills) {
            RunOptions o;
            o.mbo_path = mbo; o.symbols_path = symbols; o.tickers = tickers; o.strategy = strategy;
            o.size = size; o.latency_ms = latency_ms; o.cancel_latency_ms = cancel_latency_ms;
            o.maker_rebate = maker_rebate; o.taker_fee = taker_fee; o.max_position = max_position;
            o.start_utc = start_utc; o.end_utc = end_utc; o.gamma = gamma; o.k = k; o.no_improve = no_improve;
            o.model_path = model; o.risk_threshold = risk_threshold; o.keep_reducing = keep_reducing;
            o.pause_events = pause_events; o.pause_pre_s = pause_pre_s; o.pause_post_s = pause_post_s;
            o.futures_path = futures; o.fut_jump_bps = fut_jump_bps; o.fut_window_s = fut_window_s;
            o.fut_pause_s = fut_pause_s; o.fut_delay_ms = fut_delay_ms;
            RunResult r;
            {
                py::gil_scoped_release release;  // the replay is pure C++: let other threads run
                r = run_backtest(o);              // std::runtime_error becomes a Python RuntimeError
            }
            py::dict out;
            out["summary"] = summary_columns(r);
            if (with_fills) out["fills"] = fill_columns(r);
            py::dict pauses;
            pauses["scheduled"] = r.pauses.scheduled;
            pauses["futures"] = r.pauses.futures;
            pauses["paused_seconds"] = r.pauses.paused_seconds;
            out["pauses"] = pauses;
            out["strategy"] = r.strategy_label;
            out["seconds"] = r.seconds;
            return out;
        },
        py::arg("mbo"), py::arg("symbols"), py::arg("tickers"), py::kw_only(), py::arg("strategy") = "fixed",
        py::arg("size") = 100, py::arg("latency_ms") = 1.0, py::arg("cancel_latency_ms") = 1.0,
        py::arg("maker_rebate") = 0.0020, py::arg("taker_fee") = 0.0030, py::arg("max_position") = 500,
        py::arg("start_utc") = "02:05", py::arg("end_utc") = "08:50", py::arg("gamma") = 0.1,
        py::arg("k") = 150.0, py::arg("no_improve") = false, py::arg("model") = "",
        py::arg("risk_threshold") = 1.0, py::arg("keep_reducing") = false, py::arg("pause_events") = "",
        py::arg("pause_pre_s") = 0.0, py::arg("pause_post_s") = 0.0, py::arg("futures") = "",
        py::arg("fut_jump_bps") = 0.0, py::arg("fut_window_s") = 10.0, py::arg("fut_pause_s") = 30.0,
        py::arg("fut_delay_ms") = 4.0, py::arg("with_fills") = false,
        R"doc(Run one backtest session.

Returns a dict: 'summary' (columns per ticker), 'fills' (if with_fills), 'pauses',
'strategy', 'seconds'. Use pandas.DataFrame(result['summary']).
The GIL is released during the replay, so runs in a ThreadPoolExecutor go in parallel.)doc");
}
