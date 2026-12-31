#pragma once
// One market-by-order (MBO) message, in the project's flat binary format.
// Layout must match MBO_DTYPE in python/convert_mbo.py exactly (40 bytes, little-endian).

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace omm {

using Price = std::int64_t;  // fixed point: 1 unit = 1e-9 dollars
constexpr Price kPriceScale = 1'000'000'000;
constexpr Price kUndefPrice = std::numeric_limits<Price>::max();

namespace action {
constexpr char kAdd = 'A';
constexpr char kCancel = 'C';   // partial or full; also used to remove shares after a fill
constexpr char kModify = 'M';
constexpr char kClear = 'R';    // clear the whole book for this instrument
constexpr char kTrade = 'T';    // aggressor side of an execution: does NOT change the book
constexpr char kFill = 'F';     // resting side of an execution: does NOT change the book
}  // namespace action

namespace flag {
constexpr std::uint8_t kLast = 0x80;      // last record of an exchange event
constexpr std::uint8_t kSnapshot = 0x20;  // part of a synthetic book snapshot
}  // namespace flag

struct MboRecord {
    std::uint64_t ts_event;       // ns since epoch, UTC
    std::uint64_t order_id;
    Price price;
    std::uint32_t size;
    std::uint32_t instrument_id;
    char action;
    char side;                    // 'B' bid, 'A' ask, 'N' none
    std::uint8_t flags;
    std::uint8_t pad[5];
};
static_assert(sizeof(MboRecord) == 40, "MboRecord must match the Python converter layout");

// Reads a whole .mbo file into memory (fine for overnight files and tests).
// Throws std::runtime_error on a bad file.
std::vector<MboRecord> read_mbo_file(const std::string& path);

// Streams a .mbo file in fixed-size chunks, so full-day files (many GB) fit in memory.
//   MboReader r(path);
//   while (auto chunk = r.next()) for (const MboRecord& m : *chunk) { ... }
class MboReader {
public:
    explicit MboReader(const std::string& path, std::size_t chunk_records = 1 << 20);
    ~MboReader();
    MboReader(const MboReader&) = delete;
    MboReader& operator=(const MboReader&) = delete;

    // Next chunk, or nullptr at end of file. The pointer is valid until the next call.
    const std::vector<MboRecord>* next();
    std::uint64_t total() const { return total_; }

private:
    std::FILE* file_ = nullptr;
    std::string path_;
    std::uint64_t total_ = 0, read_ = 0;
    std::vector<MboRecord> buf_;
};

inline double to_dollars(Price p) { return static_cast<double>(p) / kPriceScale; }

}  // namespace omm
