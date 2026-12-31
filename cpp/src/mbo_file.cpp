#include <cstdio>
#include <cstring>
#include <memory>
#include <algorithm>
#include <stdexcept>

#include "omm/mbo_record.hpp"

namespace omm {

std::vector<MboRecord> read_mbo_file(const std::string& path) {
    std::unique_ptr<std::FILE, decltype(&std::fclose)> f(std::fopen(path.c_str(), "rb"), &std::fclose);
    if (!f) throw std::runtime_error("cannot open " + path);

    char magic[8];
    std::uint64_t count = 0;
    if (std::fread(magic, 1, 8, f.get()) != 8 || std::memcmp(magic, "OMMMBO1\0", 8) != 0) {
        throw std::runtime_error(path + ": not an OMM MBO file (bad magic)");
    }
    if (std::fread(&count, sizeof(count), 1, f.get()) != 1) {
        throw std::runtime_error(path + ": truncated header");
    }

    std::vector<MboRecord> records(count);
    if (count > 0 && std::fread(records.data(), sizeof(MboRecord), count, f.get()) != count) {
        throw std::runtime_error(path + ": truncated file (fewer records than the header says)");
    }
    return records;
}

MboReader::MboReader(const std::string& path, std::size_t chunk_records)
    : file_(std::fopen(path.c_str(), "rb")), path_(path) {
    if (!file_) throw std::runtime_error("cannot open " + path);
    char magic[8];
    if (std::fread(magic, 1, 8, file_) != 8 || std::memcmp(magic, "OMMMBO1\0", 8) != 0) {
        std::fclose(file_);
        throw std::runtime_error(path + ": not an OMM MBO file (bad magic)");
    }
    if (std::fread(&total_, sizeof(total_), 1, file_) != 1) {
        std::fclose(file_);
        throw std::runtime_error(path + ": truncated header");
    }
    buf_.resize(chunk_records);
}

MboReader::~MboReader() {
    if (file_) std::fclose(file_);
}

const std::vector<MboRecord>* MboReader::next() {
    if (read_ >= total_) return nullptr;
    const std::uint64_t want = std::min<std::uint64_t>(buf_.capacity(), total_ - read_);
    buf_.resize(want);
    if (std::fread(buf_.data(), sizeof(MboRecord), want, file_) != want) {
        throw std::runtime_error(path_ + ": truncated file (fewer records than the header says)");
    }
    read_ += want;
    return &buf_;
}

}  // namespace omm
