// Builds the ML dataset: one row per aggressive trade, with features computed from the
// order book and recent history JUST BEFORE the trade (omm::FeatureTracker, the same code the
// backtester's ML strategy uses), plus the mid-price 1 s / 10 s / 60 s later for labels.
//
// The question each row answers for a market maker: "if an incoming order hits my quote on
// this side right now, will the price then move against me?" So features may use the side
// that is hit but NOT the trade's size, which a market maker cannot know in advance. Size is
// written only for analysis. A sweep (several trade messages, same timestamp and side) is one
// row. Hidden executions (side 'N') are skipped.
//
// Usage: features <file.mbo> --symbols f.symbols.csv --tickers A,B,... --out rows.csv
//                 [--ref QQQ] [--model toxicity_logit.txt]   (adds the C++ risk score column)
//                 [--grid-sec 5]   direction mode: instead of one row per trade, one row per
//                                  instrument every N seconds (features with dir = +1, so
//                                  signed features point "up"), labelled with the mid
//                                  60 s and 300 s later.

#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "omm/features.hpp"
#include "omm/market.hpp"

using namespace omm;

namespace {

constexpr std::uint64_t kSec = 1'000'000'000ull;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr std::uint64_t kTradeHorizons[3] = {1 * kSec, 10 * kSec, 60 * kSec};
constexpr std::uint64_t kGridHorizons[3] = {60 * kSec, 300 * kSec, 600 * kSec};

std::unordered_map<std::uint32_t, std::string> load_symbols(const std::string& path) {
    std::unordered_map<std::uint32_t, std::string> out;
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        auto comma = line.find(',');
        if (comma == std::string::npos) continue;
        std::string t = line.substr(comma + 1);
        while (!t.empty() && (t.back() == '\r' || t.back() == ' ')) t.pop_back();
        out[static_cast<std::uint32_t>(std::stoul(line.substr(0, comma)))] = t;
    }
    return out;
}

struct Row {
    std::uint64_t ts;
    std::uint32_t inst;
    int dir;
    std::uint64_t size;
    RawFeatures f;
    double risk = kNaN;
    double mid_after[3] = {kNaN, kNaN, kNaN};
};

struct Pending {
    std::size_t last_row = std::numeric_limits<std::size_t>::max();
    std::deque<std::size_t> q[3];
};

}  // namespace

int main(int argc, char** argv) {
    std::string file, symbols_path, tickers, ref = "QQQ", out_path, model_path;
    double grid_sec = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--symbols") symbols_path = next();
        else if (a == "--tickers") tickers = next();
        else if (a == "--ref") ref = next();
        else if (a == "--out") out_path = next();
        else if (a == "--model") model_path = next();
        else if (a == "--grid-sec") grid_sec = std::stod(next());
        else file = a;
    }
    if (file.empty() || symbols_path.empty() || tickers.empty() || out_path.empty()) {
        std::cerr << "usage: features <file.mbo> --symbols f.csv --tickers A,B --out rows.csv [--ref QQQ] [--model m.txt]\n";
        return 2;
    }
    ToxicityModel model;
    const bool scoring = !model_path.empty();
    if (scoring) {
        std::string err;
        if (!model.load(model_path, &err)) {
            std::cerr << "model: " << err << "\n";
            return 2;
        }
    }

    const auto symbols = load_symbols(symbols_path);
    std::unordered_map<std::uint32_t, std::string> chosen;
    FeatureTracker tracker;
    {
        std::stringstream ss(tickers + "," + ref);
        std::string t;
        while (std::getline(ss, t, ','))
            for (const auto& [id, tk] : symbols)
                if (tk == t) { chosen[id] = tk; tracker.track(id); }
        for (const auto& [id, tk] : symbols)
            if (tk == ref) tracker.set_ref(id);
    }

    const bool grid = grid_sec > 0;
    const std::uint64_t step = static_cast<std::uint64_t>(grid_sec * 1e9);
    const std::uint64_t* kHorizons = grid ? kGridHorizons : kTradeHorizons;
    std::uint64_t next_grid = 0;

    Market market;
    std::unordered_map<std::uint32_t, Pending> pend;
    for (const auto& [id, tk] : chosen) pend[id];
    std::vector<Row> rows;
    rows.reserve(1 << 20);

    MboReader reader(file);
    while (const auto* chunk = reader.next()) {
        for (const MboRecord& m : *chunk) {
            if (!tracker.tracks(m.instrument_id)) continue;
            Pending& p = pend[m.instrument_id];
            const bool snapshot = (m.flags & flag::kSnapshot) != 0;
            const std::uint64_t now = m.ts_event;

            if (!snapshot) {
                // Labels: the mid in force at each due time is the current one (it only changes
                // through this instrument's own messages, which we're about to apply).
                const double cur = tracker.mid(m.instrument_id);
                for (int h = 0; h < 3; ++h) {
                    while (!p.q[h].empty() && rows[p.q[h].front()].ts + kHorizons[h] <= now) {
                        rows[p.q[h].front()].mid_after[h] = cur;
                        p.q[h].pop_front();
                    }
                }
            }

            if (grid && !snapshot) {
                // Emit every grid time up to this message, using the state before it.
                if (next_grid == 0) next_grid = (now / step + 1) * step;
                while (next_grid <= now) {
                    for (auto& [id, pp] : pend) {
                        Row r{};
                        r.ts = next_grid;
                        r.inst = id;
                        r.dir = 1;
                        r.size = 0;
                        r.f = tracker.compute(id, next_grid, +1, market.find(id));
                        for (double& x : r.mid_after) x = kNaN;
                        rows.push_back(r);
                        for (int h = 0; h < 3; ++h) pp.q[h].push_back(rows.size() - 1);
                    }
                    next_grid += step;
                }
            }

            if (!grid && !snapshot && m.action == action::kTrade && (m.side == 'A' || m.side == 'B')) {
                const int dir = m.side == 'B' ? 1 : -1;
                if (p.last_row < rows.size() && rows[p.last_row].ts == now && rows[p.last_row].dir == dir) {
                    rows[p.last_row].size += m.size;  // same sweep
                } else {
                    Row r{};
                    r.ts = now;
                    r.inst = m.instrument_id;
                    r.dir = dir;
                    r.size = m.size;
                    r.f = tracker.compute(m.instrument_id, now, dir, market.find(m.instrument_id));
                    r.risk = scoring ? model.score(r.f) : kNaN;
                    for (double& x : r.mid_after) x = kNaN;
                    rows.push_back(r);
                    p.last_row = rows.size() - 1;
                    for (int h = 0; h < 3; ++h) p.q[h].push_back(p.last_row);
                }
            }

            tracker.before(m);
            const OrderBook& book = market.apply(m);
            tracker.after(m, book);
        }
    }

    std::ofstream out(out_path);
    out << "ts_ns,ticker,dir,size,mid,spread_bps,spread_ticks,imb1,imb5,hit_queue,opp_queue,flow1,flow10,flow60,"
           "ntr10,ret1,ret10,ret60,vol60,upd1,upd10,since_bbo_ms,since_trade_ms,last_same_dir,ref_ret10,ref_ret60,"
           "ret300,flow300,ntr300,ref_ret300,"
        << (grid ? "mid_60s,mid_300s,mid_600s" : "mid_1s,mid_10s,mid_60s") << (scoring ? ",risk_cpp" : "") << "\n";
    out << std::setprecision(10);
    for (const Row& r : rows) {
        const RawFeatures& f = r.f;
        out << r.ts << ',' << chosen[r.inst] << ',' << r.dir << ',' << r.size << ',' << f.mid << ',' << f.spread_bps
            << ',' << f.spread_ticks << ',' << f.imb1 << ',' << f.imb5 << ',' << f.hit_queue << ',' << f.opp_queue
            << ',' << f.flow1 << ',' << f.flow10 << ',' << f.flow60 << ',' << f.ntr10 << ',' << f.ret1 << ','
            << f.ret10 << ',' << f.ret60 << ',' << f.vol60 << ',' << f.upd1 << ',' << f.upd10 << ','
            << f.since_bbo_ms << ',' << f.since_trade_ms << ',' << f.last_same_dir << ',' << f.ref_ret10 << ','
            << f.ref_ret60 << ',' << f.ret300 << ',' << f.flow300 << ',' << f.ntr300 << ',' << f.ref_ret300 << ','
            << r.mid_after[0] << ',' << r.mid_after[1] << ',' << r.mid_after[2];
        if (scoring) out << ',' << r.risk;
        out << '\n';
    }
    std::cerr << file.substr(file.find_last_of('/') + 1) << ": " << rows.size() << (grid ? " grid rows\n" : " trade rows\n");
    return 0;
}
