#pragma once
// One complete backtest run: load a session, build the strategy for each chosen stock,
// replay (optionally merged with an index-futures feed), flatten, and return the results.
// Shared by the command-line tool (tools/backtest.cpp) and the Python module (python/bindings.cpp),
// so both always run exactly the same code.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "omm/backtest.hpp"

namespace omm {

struct RunOptions {
    std::string mbo_path, symbols_path;
    std::vector<std::string> tickers;
    std::string strategy = "fixed";  // "fixed" or "inventory"
    std::uint32_t size = 100;
    double latency_ms = 1, cancel_latency_ms = 1;
    double maker_rebate = 0.0020, taker_fee = 0.0030;
    std::int64_t max_position = 500;
    std::string start_utc = "02:05", end_utc = "08:50";  // quoting window (UTC clock)
    // Inventory-aware (Avellaneda-Stoikov) parameters.
    double gamma = 0.1, k = 150.0;
    bool no_improve = false;
    bool cross_fills = false;
    // ML toxicity filter.
    std::string model_path;
    double risk_threshold = 1.0;
    bool keep_reducing = false;
    // Event pauses.
    std::string pause_events;  // ET clock times, e.g. "22:00,01:00"
    double pause_pre_s = 0, pause_post_s = 0;
    std::string futures_path;  // CSV ts_ns,mid
    double fut_jump_bps = 0, fut_window_s = 10, fut_pause_s = 30, fut_delay_ms = 4;
    double utc_offset_h = 5;   // US Eastern = UTC-5 in winter
};

struct RunResult {
    std::vector<InstrumentResult> results;
    std::unordered_map<std::uint32_t, std::string> tickers;  // instrument id -> ticker
    std::vector<Fill> fills;
    PauseStats pauses;
    std::string strategy_label;  // e.g. "fixed", "inventory_ml"
    double seconds = 0;          // wall-clock run time
};

// Throws std::runtime_error with a readable message on bad input.
RunResult run_backtest(const RunOptions& opt);

}  // namespace omm
