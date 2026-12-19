#pragma once

// Helpers that the world-model loop and the catch agent share, which write their JSON-lines logs, compute the
// statistics of their summaries and dump named buffers that a script can compare bit for bit with the Python
// implementation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace examples {

// One JSON object per line, flushed as it is written, as json.dumps writes the logs of the Python programs.
class JsonLog {
public:
    explicit JsonLog(const std::string& path) : out_(path) {
        if (!out_) throw std::runtime_error("cannot write " + path);
    }
    void record(const nlohmann::json& j) {
        out_ << j.dump() << "\n";
        out_.flush();
    }

private:
    std::ofstream out_;
};

// The median and the linearly interpolated percentile, as numpy computes them.
inline double median(std::vector<double> x) {
    if (x.empty()) return 0.0;
    std::sort(x.begin(), x.end());
    size_t n = x.size();
    return n % 2 ? x[n / 2] : 0.5 * (x[n / 2 - 1] + x[n / 2]);
}

inline double percentile(std::vector<double> x, double q) {
    if (x.empty()) return 0.0;
    std::sort(x.begin(), x.end());
    double pos = q / 100.0 * static_cast<double>(x.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = std::min(lo + 1, x.size() - 1);
    return x[lo] + (pos - static_cast<double>(lo)) * (x[hi] - x[lo]);
}

inline double mean(const std::vector<float>& x, size_t begin, size_t end) {
    double s = 0.0;
    for (size_t i = begin; i < end; ++i) s += x[i];
    return end > begin ? s / static_cast<double>(end - begin) : 0.0;
}

// Named arrays of fp32 or int32 values in one file. Each array is a name length (uint32), the name, a type byte
// (0 for fp32 and 1 for int32), a count (uint64) and the values.
class Dump {
public:
    explicit Dump(const std::string& path) : f_(std::fopen(path.c_str(), "wb")) {
        if (!f_) throw std::runtime_error("cannot write " + path);
    }
    ~Dump() { std::fclose(f_); }
    Dump(const Dump&) = delete;
    Dump& operator=(const Dump&) = delete;
    void add(const std::string& name, const std::vector<float>& x) { write(name, 0, x.data(), x.size()); }
    void add(const std::string& name, const std::vector<int32_t>& x) { write(name, 1, x.data(), x.size()); }

private:
    void write(const std::string& name, uint8_t type, const void* data, uint64_t count) {
        uint32_t len = static_cast<uint32_t>(name.size());
        std::fwrite(&len, 4, 1, f_);
        std::fwrite(name.data(), 1, len, f_);
        std::fwrite(&type, 1, 1, f_);
        std::fwrite(&count, 8, 1, f_);
        std::fwrite(data, 4, count, f_);
    }
    std::FILE* f_;
};

// A float32 array in the .npy format of NumPy (version 1.0), which np.load reads.
inline void save_npy(const std::string& path, const std::vector<float>& x, const std::vector<size_t>& shape) {
    std::string dims;
    for (size_t d : shape) dims += std::to_string(d) + ", ";
    if (shape.size() > 1) dims.resize(dims.size() - 2);
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    header.append(64 - (10 + header.size() + 1) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write("\x93NUMPY\x01\x00", 8);
    uint16_t len = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&len), 2);
    out << header;
    out.write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size() * 4));
}

// The integers of a comma-separated list such as "3000,6000,9000".
inline std::vector<int> parse_ints(const std::string& s) {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string part = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!part.empty()) out.push_back(std::stoi(part));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

}  // namespace examples
