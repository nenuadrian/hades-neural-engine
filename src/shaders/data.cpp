#include <hne/shaders/data.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <stdexcept>
#include <unordered_map>

namespace hne::shaders {

// ── Rng ─────────────────────────────────────────────────────────────────────

namespace {

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

}  // namespace

Rng::Rng(uint64_t seed) {
    uint64_t x = seed;
    for (auto& s : s_) s = splitmix64(x);
}

uint64_t Rng::next() {
    uint64_t result = rotl(s_[1] * 5, 7) * 9;
    uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return result;
}

double Rng::uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

double Rng::normal() {
    if (has_spare_) {
        has_spare_ = false;
        return spare_;
    }
    double u1 = 0.0;
    while (u1 <= 0.0) u1 = uniform();
    double u2 = uniform();
    double r = std::sqrt(-2.0 * std::log(u1));
    spare_ = r * std::sin(2.0 * std::numbers::pi * u2);
    has_spare_ = true;
    return r * std::cos(2.0 * std::numbers::pi * u2);
}

uint64_t Rng::below(uint64_t n) {
    // rejection keeps the draw uniform when n does not divide 2^64
    uint64_t limit = UINT64_MAX - UINT64_MAX % n;
    uint64_t x = next();
    while (x >= limit) x = next();
    return x % n;
}

// ── TokenFile ───────────────────────────────────────────────────────────────

TokenFile::TokenFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    int32_t header[256];
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || header[0] != 20240520 || header[1] != 1) throw std::runtime_error(path + " is not an llm.c token file");
    tokens_.resize(static_cast<size_t>(header[2]));
    in.read(reinterpret_cast<char*>(tokens_.data()), static_cast<std::streamsize>(tokens_.size() * 2));
    if (!in) throw std::runtime_error(path + " ended early");
}

void TokenFile::sample(Rng& rng, uint32_t B, uint32_t T, std::vector<int32_t>& x, std::vector<int32_t>& y) const {
    x.resize(size_t{B} * T);
    y.resize(size_t{B} * T);
    for (uint32_t b = 0; b < B; ++b) {
        size_t start = rng.below(tokens_.size() - T - 1);
        for (uint32_t t = 0; t < T; ++t) {
            x[size_t{b} * T + t] = tokens_[start + t];
            y[size_t{b} * T + t] = tokens_[start + t + 1];
        }
    }
}

void TokenFile::window(size_t start, uint32_t B, uint32_t T, std::vector<int32_t>& x, std::vector<int32_t>& y) const {
    if (start + size_t{B} * T + 1 > tokens_.size()) throw std::out_of_range("TokenFile::window past the end");
    x.resize(size_t{B} * T);
    y.resize(size_t{B} * T);
    for (size_t i = 0; i < size_t{B} * T; ++i) {
        x[i] = tokens_[start + i];
        y[i] = tokens_[start + i + 1];
    }
}

// ── Tokenizer ───────────────────────────────────────────────────────────────

Tokenizer::Tokenizer(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    int32_t header[256];
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || header[0] != 20240328 || (header[1] != 1 && header[1] != 2)) {
        throw std::runtime_error(path + " is not an llm.c tokenizer file");
    }
    table_.resize(static_cast<size_t>(header[2]));
    if (header[1] == 2) eot_ = header[3];
    for (auto& token : table_) {
        unsigned char len = 0;
        in.read(reinterpret_cast<char*>(&len), 1);
        token.resize(len);
        in.read(token.data(), len);
        longest_ = std::max<size_t>(longest_, len);
    }
    if (!in) throw std::runtime_error(path + " ended early");
}

std::string Tokenizer::decode(int32_t token) const {
    if (token < 0 || static_cast<size_t>(token) >= table_.size()) return "";
    return table_[static_cast<size_t>(token)];
}

std::string Tokenizer::decode(std::span<const int32_t> tokens) const {
    std::string out;
    for (int32_t t : tokens) out += decode(t);
    return out;
}

std::vector<int32_t> Tokenizer::encode_greedy(const std::string& text) const {
    std::unordered_map<std::string, int32_t> index;
    for (size_t i = 0; i < table_.size(); ++i) {
        if (static_cast<int32_t>(i) != eot_ && !table_[i].empty()) index.emplace(table_[i], static_cast<int32_t>(i));
    }
    std::vector<int32_t> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t len = std::min(longest_, text.size() - pos);
        for (; len > 0; --len) {
            auto it = index.find(text.substr(pos, len));
            if (it != index.end()) {
                out.push_back(it->second);
                break;
            }
        }
        if (len == 0) throw std::runtime_error("no token covers byte " + std::to_string(pos) + " of the prompt");
        pos += len;
    }
    return out;
}

int32_t sample_token(std::span<const float> probs, uint32_t vocab, Rng& rng, float temperature, uint32_t top_k) {
    std::vector<double> p(probs.begin(), probs.begin() + std::min<size_t>(vocab, probs.size()));
    if (top_k && top_k < p.size()) {
        std::vector<double> sorted = p;
        std::nth_element(sorted.begin(), sorted.end() - top_k, sorted.end());
        double cut = *(sorted.end() - top_k);
        for (double& x : p) x = x >= cut ? x : 0.0;
    }
    double sum = 0.0;
    for (double& x : p) sum += (x = std::pow(x, 1.0 / temperature));
    double r = rng.uniform() * sum;
    for (size_t i = 0; i < p.size(); ++i) {
        r -= p[i];
        if (r < 0.0) return static_cast<int32_t>(i);
    }
    return static_cast<int32_t>(p.size() - 1);
}

}  // namespace hne::shaders
