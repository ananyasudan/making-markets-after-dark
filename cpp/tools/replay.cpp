// Replays a .mbo file through the order books and reports speed and data-quality checks.
// Optional outputs:
//   --bbo-out     every book's best bid/ask sampled on a fixed clock (validation, markouts)
//   --trades-out  every visible trade with the best bid/ask just before it (spread analysis)
//   --tickers     restrict both outputs to a comma-separated list of tickers
//
// Usage:
//   replay <file.mbo> [--symbols f.symbols.csv] [--bbo-out out.csv]
//          [--interval-sec 60 | --interval-ms 1000] [--trades-out trades.csv] [--tickers A,B,C]

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>

#include "omm/market.hpp"

using namespace omm;

namespace {

std::unordered_map<std::uint32_t, std::string> load_symbols(const std::string& path) {
    std::unordered_map<std::uint32_t, std::string> out;
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);  // header
    while (std::getline(in, line)) {
        auto comma = line.find(',');
        if (comma == std::string::npos) continue;
        std::string ticker = line.substr(comma + 1);
        while (!ticker.empty() && (ticker.back() == '\r' || ticker.back() == ' ')) ticker.pop_back();
        out[static_cast<std::uint32_t>(std::stoul(line.substr(0, comma)))] = ticker;
    }
    return out;
}

struct Args {
    std::string file, symbols, bbo_out, trades_out, tickers;
    std::uint64_t interval_ns = 60ull * 1'000'000'000ull;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--symbols" && i + 1 < argc) a.symbols = argv[++i];
        else if (s == "--bbo-out" && i + 1 < argc) a.bbo_out = argv[++i];
        else if (s == "--interval-sec" && i + 1 < argc) a.interval_ns = std::stoull(argv[++i]) * 1'000'000'000ull;
        else if (s == "--interval-ms" && i + 1 < argc) a.interval_ns = std::stoull(argv[++i]) * 1'000'000ull;
        else if (s == "--trades-out" && i + 1 < argc) a.trades_out = argv[++i];
        else if (s == "--tickers" && i + 1 < argc) a.tickers = argv[++i];
        else a.file = s;
    }
    if (a.file.empty()) {
        std::cerr << "usage: replay <file.mbo> [--symbols f.csv] [--bbo-out out.csv] [--interval-sec 60 | "
                     "--interval-ms 1000] [--trades-out trades.csv] [--tickers A,B,C]\n";
        std::exit(2);
    }
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse(argc, argv);
    const auto symbols = args.symbols.empty() ? decltype(load_symbols("")){} : load_symbols(args.symbols);
    auto name = [&](std::uint32_t id) {
        auto it = symbols.find(id);
        return it == symbols.end() ? std::to_string(id) : it->second;
    };

    // Optional ticker filter -> set of instrument ids.
    std::unordered_map<std::uint32_t, bool> wanted;
    if (!args.tickers.empty()) {
        std::stringstream ss(args.tickers);
        std::string t;
        while (std::getline(ss, t, ',')) {
            for (const auto& [id, tick] : symbols) if (tick == t) wanted[id] = true;
        }
        if (wanted.empty()) {
            std::cerr << "none of --tickers found in the symbols file\n";
            return 2;
        }
    }
    auto selected = [&](std::uint32_t id) { return wanted.empty() || wanted.count(id) > 0; };

    std::ofstream trades;
    if (!args.trades_out.empty()) {
        trades.open(args.trades_out);
        trades << "ts_ns,instrument_id,ticker,price,size,side,bid_px,bid_sz,ask_px,ask_sz\n";
        trades << std::fixed << std::setprecision(6);
    }

    MboReader reader(args.file);
    const auto t_start = std::chrono::steady_clock::now();

    Market market;
    std::unordered_map<std::uint32_t, std::uint64_t> crossed_events, messages;
    std::uint64_t events = 0;

    std::ofstream bbo;
    std::uint64_t next_sample = 0;
    if (!args.bbo_out.empty()) {
        bbo.open(args.bbo_out);
        bbo << "ts_ns,instrument_id,ticker,bid_px,bid_sz,ask_px,ask_sz\n";
        bbo << std::fixed << std::setprecision(6);  // exact for prices on a 1e-6 grid or coarser
    }
    auto sample_all = [&](std::uint64_t ts) {
        for (const auto& [id, book] : market.books()) {
            if (!selected(id)) continue;
            auto b = book.best_bid();
            auto a = book.best_ask();
            bbo << ts << ',' << id << ',' << name(id) << ',';
            if (b) bbo << to_dollars(b->price) << ',' << b->size; else bbo << ',';
            bbo << ',';
            if (a) bbo << to_dollars(a->price) << ',' << a->size; else bbo << ',';
            bbo << '\n';
        }
    };

    std::uint64_t n_messages = 0;
    while (const auto* chunk = reader.next()) {
      for (const MboRecord& m : *chunk) {
        ++n_messages;
        // Snapshot records carry each resting order's ORIGINAL timestamp (possibly hours
        // earlier), so they must not drive the sampling clock. The clock starts at the first
        // live message, once the snapshot has rebuilt the book.
        const bool snapshot = (m.flags & flag::kSnapshot) != 0;
        if (bbo.is_open() && next_sample == 0 && !snapshot) {
            next_sample = (m.ts_event / args.interval_ns + 1) * args.interval_ns;
        }
        // Sample the state *before* this message if it crosses a sampling boundary.
        if (bbo.is_open() && !snapshot && next_sample != 0) {
            while (m.ts_event >= next_sample) {
                sample_all(next_sample);
                next_sample += args.interval_ns;
            }
        }
        // A visible trade (T with an aggressor side) arrives before the fill/cancel records
        // that update the book, so the book here still shows the pre-trade quote.
        if (trades.is_open() && !snapshot && m.action == action::kTrade && m.side != 'N' &&
            selected(m.instrument_id)) {
            if (const OrderBook* pre = market.find(m.instrument_id)) {
                auto b = pre->best_bid();
                auto a = pre->best_ask();
                trades << m.ts_event << ',' << m.instrument_id << ',' << name(m.instrument_id) << ','
                       << to_dollars(m.price) << ',' << m.size << ',' << m.side << ',';
                if (b) trades << to_dollars(b->price) << ',' << b->size; else trades << ',';
                trades << ',';
                if (a) trades << to_dollars(a->price) << ',' << a->size; else trades << ',';
                trades << '\n';
            }
        }
        OrderBook& book = market.apply(m);
        ++messages[m.instrument_id];
        // Only check consistency at the end of an exchange event: mid-event the book can be
        // briefly crossed (e.g. between an aggressive add and the executions it causes).
        if (m.flags & flag::kLast) {
            ++events;
            if (book.crossed_or_locked()) ++crossed_events[m.instrument_id];
        }
      }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double run_s = std::chrono::duration<double>(t_end - t_start).count();

    BookStats total;
    for (const auto& [id, book] : market.books()) {
        const BookStats& s = book.stats();
        total.adds += s.adds; total.cancels += s.cancels; total.modifies += s.modifies;
        total.trades += s.trades; total.fills += s.fills; total.clears += s.clears;
        total.unknown_order += s.unknown_order; total.duplicate_add += s.duplicate_add;
        total.oversized_cancel += s.oversized_cancel;
    }
    std::uint64_t crossed_total = 0;
    for (const auto& [id, n] : crossed_events) crossed_total += n;

    std::printf("file:            %s\n", args.file.c_str());
    std::printf("messages:        %llu (%llu complete events)\n", (unsigned long long)n_messages, (unsigned long long)events);
    std::printf("instruments:     %zu\n", market.books().size());
    std::printf("replay time:     %.2f s incl. disk reads (%.1f million messages/s)\n", run_s, n_messages / run_s / 1e6);
    std::printf("adds %llu, cancels %llu, modifies %llu, clears %llu, trades %llu, fills %llu\n",
                (unsigned long long)total.adds, (unsigned long long)total.cancels,
                (unsigned long long)total.modifies, (unsigned long long)total.clears,
                (unsigned long long)total.trades, (unsigned long long)total.fills);
    std::printf("\nDATA-QUALITY CHECKS (all should be 0 or near 0)\n");
    std::printf("  unknown order ids:   %llu\n", (unsigned long long)total.unknown_order);
    std::printf("  duplicate adds:      %llu\n", (unsigned long long)total.duplicate_add);
    std::printf("  oversized cancels:   %llu\n", (unsigned long long)total.oversized_cancel);
    std::printf("  crossed/locked after an event: %llu\n", (unsigned long long)crossed_total);

    // Busiest instruments with their final book.
    std::vector<std::pair<std::uint32_t, std::uint64_t>> busiest(messages.begin(), messages.end());
    std::sort(busiest.begin(), busiest.end(), [](auto& x, auto& y) { return x.second > y.second; });
    std::printf("\nBUSIEST 10: messages | orders resting at end | final best bid x ask\n");
    for (std::size_t i = 0; i < std::min<std::size_t>(10, busiest.size()); ++i) {
        const auto id = busiest[i].first;
        const OrderBook* book = market.find(id);
        auto b = book->best_bid();
        auto a = book->best_ask();
        std::printf("  %-6s %10llu | %6zu | %s x %s\n", name(id).c_str(), (unsigned long long)busiest[i].second,
                    book->order_count(),
                    b ? (std::to_string(to_dollars(b->price)).substr(0, 8) + " (" + std::to_string(b->size) + ")").c_str() : "-",
                    a ? (std::to_string(to_dollars(a->price)).substr(0, 8) + " (" + std::to_string(a->size) + ")").c_str() : "-");
    }
    if (bbo.is_open()) std::printf("\nbid/ask samples written to %s\n", args.bbo_out.c_str());
    if (trades.is_open()) std::printf("trades written to %s\n", args.trades_out.c_str());
    return 0;
}
