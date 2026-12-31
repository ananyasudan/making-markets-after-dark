#include "omm/run.hpp"

#include <chrono>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "omm/features.hpp"
#include "omm/strategies.hpp"

namespace omm {

namespace {

std::unordered_map<std::uint32_t, std::string> load_symbols(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open symbols file " + path);
    std::unordered_map<std::uint32_t, std::string> out;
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

std::uint64_t hhmm_ns(const std::string& s) {
    const auto colon = s.find(':');
    if (colon == std::string::npos) throw std::runtime_error("expected HH:MM, got '" + s + "'");
    return (std::stoull(s.substr(0, colon)) * 3600 + std::stoull(s.substr(colon + 1)) * 60) * kNsPerSec;
}

}  // namespace

RunResult run_backtest(const RunOptions& opt) {
    const auto t0 = std::chrono::steady_clock::now();
    if (opt.mbo_path.empty() || opt.symbols_path.empty() || opt.tickers.empty())
        throw std::runtime_error("need an .mbo file, a symbols file and at least one ticker");
    if (opt.strategy != "fixed" && opt.strategy != "inventory")
        throw std::runtime_error("strategy must be 'fixed' or 'inventory', got '" + opt.strategy + "'");

    BacktestConfig cfg;
    cfg.order_latency_ns = static_cast<std::uint64_t>(opt.latency_ms * 1e6);
    cfg.cancel_latency_ns = static_cast<std::uint64_t>(opt.cancel_latency_ms * 1e6);
    cfg.maker_rebate = opt.maker_rebate;
    cfg.taker_fee = opt.taker_fee;
    cfg.max_position = opt.max_position;
    cfg.cross_fills = opt.cross_fills;
    cfg.fut_jump_bps = opt.fut_jump_bps;
    cfg.fut_window_ns = static_cast<std::uint64_t>(opt.fut_window_s * 1e9);
    cfg.fut_pause_ns = static_cast<std::uint64_t>(opt.fut_pause_s * 1e9);

    ToxicityModel model;
    if (!opt.model_path.empty()) {
        std::string err;
        if (!model.load(opt.model_path, &err)) throw std::runtime_error("model: " + err);
    }
    const auto symbols = load_symbols(opt.symbols_path);
    RunResult res;
    for (const std::string& t : opt.tickers)
        for (const auto& [id, tk] : symbols)
            if (tk == t) res.tickers[id] = tk;
    if (res.tickers.empty()) throw std::runtime_error("none of the tickers are in " + opt.symbols_path);
    res.strategy_label = opt.strategy + (opt.model_path.empty() ? "" : "_ml");

    // Live features for the ML filter: our instruments plus QQQ as the market reference.
    FeatureTracker tracker;
    for (const auto& [id, tk] : res.tickers) tracker.track(id);
    for (const auto& [id, tk] : symbols)
        if (tk == "QQQ") tracker.set_ref(id);

    // Index futures (ts_ns,mid), seen fut_delay_ms after the CME timestamp (Chicago -> New Jersey).
    std::vector<std::pair<std::uint64_t, double>> fut;
    if (!opt.futures_path.empty()) {
        std::ifstream fin(opt.futures_path);
        if (!fin) throw std::runtime_error("cannot open futures file " + opt.futures_path);
        std::string line;
        std::getline(fin, line);
        const std::uint64_t delay = static_cast<std::uint64_t>(opt.fut_delay_ms * 1e6);
        while (std::getline(fin, line)) {
            const auto comma = line.find(',');
            if (comma == std::string::npos) continue;
            fut.emplace_back(std::stoull(line.substr(0, comma)) + delay, std::stod(line.substr(comma + 1)));
        }
    }
    if (cfg.fut_jump_bps > 0 && fut.empty()) throw std::runtime_error("fut_jump_bps needs a futures file");
    std::size_t fi = 0;

    MboReader reader(opt.mbo_path);
    std::unique_ptr<Backtester> bt;
    while (const auto* chunk = reader.next()) {
        for (const MboRecord& m : *chunk) {
            if (!bt && !(m.flags & flag::kSnapshot)) {
                const std::uint64_t day = m.ts_event - m.ts_event % (86400 * kNsPerSec);
                cfg.start_ns = day + hhmm_ns(opt.start_utc);
                cfg.end_ns = day + hhmm_ns(opt.end_utc);
                // Scheduled pauses: ET clock time -> UTC on the same night.
                if (!opt.pause_events.empty()) {
                    std::stringstream ss(opt.pause_events);
                    std::string e;
                    while (std::getline(ss, e, ',')) {
                        const std::uint64_t et_min = hhmm_ns(e) / (60 * kNsPerSec);
                        const std::uint64_t utc_min =
                            (et_min + static_cast<std::uint64_t>(opt.utc_offset_h * 60)) % (24 * 60);
                        const std::uint64_t t = day + utc_min * 60 * kNsPerSec;
                        cfg.pause_windows.emplace_back(t - static_cast<std::uint64_t>(opt.pause_pre_s * 1e9),
                                                       t + static_cast<std::uint64_t>(opt.pause_post_s * 1e9));
                    }
                }
                while (fi < fut.size() && fut[fi].first < m.ts_event) ++fi;  // before the replay starts
                bt = std::make_unique<Backtester>(cfg);
                if (!opt.model_path.empty()) {
                    bt->set_tracker(&tracker);
                    bt->set_fill_scorer(&model);
                }
                for (const auto& [id, tk] : res.tickers) {
                    std::unique_ptr<Strategy> s;
                    if (opt.strategy == "inventory") {
                        AvellanedaStoikov::Params p;
                        p.size = opt.size;
                        p.gamma = opt.gamma;
                        p.k = opt.k;
                        p.allow_improve = !opt.no_improve;
                        s = std::make_unique<AvellanedaStoikov>(p);
                    } else {
                        s = std::make_unique<JoinBest>(opt.size);
                    }
                    if (!opt.model_path.empty())
                        s = std::make_unique<ToxicityFilter>(std::move(s), &model, opt.risk_threshold,
                                                             opt.keep_reducing);
                    bt->add(id, std::move(s));
                }
            }
            if (bt) {
                // Merge the futures feed in time order: everything seen up to this message.
                if (!(m.flags & flag::kSnapshot))
                    while (fi < fut.size() && fut[fi].first <= m.ts_event) {
                        bt->on_futures(fut[fi].first, fut[fi].second);
                        ++fi;
                    }
                bt->on_message(m);
            }
        }
    }
    if (!bt) throw std::runtime_error("no live messages in " + opt.mbo_path);
    bt->finish();
    res.results = bt->results();
    res.fills = bt->fills();
    res.pauses = bt->pause_stats();
    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

}  // namespace omm
