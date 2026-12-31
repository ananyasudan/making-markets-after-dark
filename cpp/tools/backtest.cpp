// Runs a market-making strategy on one replayed session.
//
// Usage:
//   backtest <file.mbo> --symbols f.symbols.csv --tickers QQQ,NVDA --strategy fixed|inventory
//            [--size 100] [--latency-ms 1] [--cancel-latency-ms 1] [--rebate 0.002] [--fee 0.003]
//            [--max-pos 500] [--start-utc 02:05] [--end-utc 08:50]
//            [--gamma 0.1] [--k 150] [--no-improve]
//            [--model toxicity_logit.txt --risk-threshold 0.5 [--keep-reducing]]   (ML filter)
//            [--pause-events 22:00,01:00 --pause-pre-s 60 --pause-post-s 60]
//            [--futures nq.csv --fut-jump-bps 5 --fut-window-s 10 --fut-pause-s 30 --fut-delay-ms 4]
//            [--utc-offset-h 5]   (US Eastern = UTC-5 in winter; event times are ET clock times)
//            [--summary-out s.csv] [--fills-out f.csv] [--tag label] [--cross-fills]
//
// --start-utc/--end-utc are clock times on the UTC date of the first live message
// (night session: 02:00-08:55 UTC in winter = 9:00 pm-3:55 am ET).

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "omm/run.hpp"

using namespace omm;

int main(int argc, char** argv) {
    RunOptions o;
    std::string tickers, summary_out, fills_out, tag;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() {
            if (i + 1 >= argc) throw std::runtime_error("missing value after " + a);
            return std::string(argv[++i]);
        };
        try {
            if (a == "--symbols") o.symbols_path = next();
            else if (a == "--tickers") tickers = next();
            else if (a == "--strategy") o.strategy = next();
            else if (a == "--size") o.size = std::stoul(next());
            else if (a == "--latency-ms") o.latency_ms = std::stod(next());
            else if (a == "--cancel-latency-ms") o.cancel_latency_ms = std::stod(next());
            else if (a == "--rebate") o.maker_rebate = std::stod(next());
            else if (a == "--fee") o.taker_fee = std::stod(next());
            else if (a == "--max-pos") o.max_position = std::stoll(next());
            else if (a == "--start-utc") o.start_utc = next();
            else if (a == "--end-utc") o.end_utc = next();
            else if (a == "--gamma") o.gamma = std::stod(next());
            else if (a == "--k") o.k = std::stod(next());
            else if (a == "--summary-out") summary_out = next();
            else if (a == "--fills-out") fills_out = next();
            else if (a == "--tag") tag = next();
            else if (a == "--cross-fills") o.cross_fills = true;
            else if (a == "--no-improve") o.no_improve = true;
            else if (a == "--model") o.model_path = next();
            else if (a == "--risk-threshold") o.risk_threshold = std::stod(next());
            else if (a == "--keep-reducing") o.keep_reducing = true;
            else if (a == "--pause-events") o.pause_events = next();
            else if (a == "--pause-pre-s") o.pause_pre_s = std::stod(next());
            else if (a == "--pause-post-s") o.pause_post_s = std::stod(next());
            else if (a == "--futures") o.futures_path = next();
            else if (a == "--fut-jump-bps") o.fut_jump_bps = std::stod(next());
            else if (a == "--fut-window-s") o.fut_window_s = std::stod(next());
            else if (a == "--fut-pause-s") o.fut_pause_s = std::stod(next());
            else if (a == "--fut-delay-ms") o.fut_delay_ms = std::stod(next());
            else if (a == "--utc-offset-h") o.utc_offset_h = std::stod(next());
            else if (a.rfind("--", 0) == 0) throw std::runtime_error("unknown option " + a);
            else o.mbo_path = a;
        } catch (const std::exception& e) {
            std::cerr << "backtest: " << e.what() << "\n";
            return 2;
        }
    }
    {
        std::stringstream ss(tickers);
        std::string t;
        while (std::getline(ss, t, ',')) o.tickers.push_back(t);
    }

    RunResult res;
    try {
        res = run_backtest(o);
    } catch (const std::exception& e) {
        std::cerr << "backtest: " << e.what() << "\n";
        return 2;
    }

    // Summary per instrument.
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    const bool header = !summary_out.empty() && !std::ifstream(summary_out).good();
    if (header || summary_out.empty()) {
        os << "tag,file,strategy,ticker,orders,cancels,maker_fills,maker_shares,max_abs_pos,"
              "spread_capture,markout_1s,markout_10s,markout_60s,markout_300s,rebates,fees,flatten_shares,"
              "pnl,pnl_no_rebate,shares_level,shares_through,shares_cross,cross_fills,"
              "pauses_scheduled,pauses_futures,paused_seconds\n";
    }
    const std::string file = o.mbo_path.substr(o.mbo_path.find_last_of('/') + 1);
    for (const InstrumentResult& r : res.results) {
        os << tag << ',' << file << ',' << res.strategy_label << ',' << res.tickers[r.instrument_id] << ','
           << r.orders_sent << ',' << r.cancels_sent << ',' << r.maker_fills << ',' << r.maker_shares << ','
           << r.max_abs_position << ',' << r.spread_capture;
        for (double mk : r.markout_pnl) os << ',' << mk;
        os << ',' << r.rebates << ',' << r.fees << ',' << r.taker_shares << ',' << r.pnl() << ','
           << (r.pnl() - r.rebates) << ',' << r.shares_level << ',' << r.shares_through << ','
           << r.shares_cross << ',' << (o.cross_fills ? 1 : 0) << ',' << res.pauses.scheduled << ','
           << res.pauses.futures << ',' << res.pauses.paused_seconds << '\n';
    }
    if (summary_out.empty()) {
        std::cout << os.str();
    } else {
        std::ofstream(summary_out, std::ios::app) << os.str();
    }

    if (!fills_out.empty()) {
        std::ofstream f(fills_out);
        f << "ts_ns,ticker,side,price,qty,maker,reason,risk,mid,mid_1s,mid_10s,mid_60s,mid_300s\n"
          << std::setprecision(10);
        for (const Fill& x : res.fills) {
            f << x.ts << ',' << res.tickers[x.instrument_id] << ',' << x.side << ',' << to_dollars(x.price) << ','
              << x.qty << ',' << (x.maker ? 1 : 0) << ',' << x.reason << ',' << x.risk << ',' << x.mid;
            for (double m : x.mid_after) f << ',' << m;
            f << '\n';
        }
    }
    return 0;
}
