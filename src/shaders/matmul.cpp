#include <hne/shaders/matmul.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace hne::shaders {

namespace {

std::string fill_template(std::string src, const std::map<std::string, std::string>& values) {
    for (const auto& [key, value] : values) {
        const std::string pattern = "{" + key + "}";
        for (size_t pos = src.find(pattern); pos != std::string::npos; pos = src.find(pattern, pos + value.size())) {
            src.replace(pos, pattern.size(), value);
        }
    }
    return src;
}

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace

MatMulKind matmul_kind_from_string(const std::string& name) {
    if (name == "tiled") return MatMulKind::Tiled;
    throw std::invalid_argument("unknown matrix product '" + name + "', expected tiled");
}

std::string to_string(MatMulKind kind) {
    switch (kind) {
    case MatMulKind::Tiled:
        return "tiled";
    }
    return "unknown";
}

// ── Tiled ───────────────────────────────────────────────────────────────────

TiledMatMul::TiledMatMul(Device& dev, bool a_k_contig, bool b_n_contig, Tile tile) : t_(tile) {
    auto s = [](auto v) { return std::to_string(v); };
    std::string src = fill_template(dev.read_source("matmul.slang.in"), {{"BM", s(t_.BM)},
                                                                         {"BN", s(t_.BN)},
                                                                         {"BK", s(t_.BK)},
                                                                         {"TM", s(t_.TM)},
                                                                         {"TN", s(t_.TN)},
                                                                         {"A_K_CONTIG", a_k_contig ? "1" : "0"},
                                                                         {"B_N_CONTIG", b_n_contig ? "1" : "0"}});
    std::string name = "matmul_" + s(t_.BM) + "_" + s(t_.BN) + "_" + s(t_.BK) + "_" + s(t_.TM) + "_" + s(t_.TN) +
                       "_" + (a_k_contig ? "1" : "0") + (b_n_contig ? "1" : "0");
    kernel_ = dev.kernel_from_source(name, src, "matmul");
}

void TiledMatMul::operator()(Encoder& enc, const Buffer& A, const Buffer& B, const Buffer& C, uint32_t M, uint32_t N,
                             uint32_t K, Strides sA, Strides sB, const GemmOptions& o) {
    const Batch& b = o.batch;
    kernel_.dispatch_groups(enc, {ceil_div(N, t_.BN), ceil_div(M, t_.BM), b.count},
                            {{"A", A},
                             {"B", B},
                             {"C", C},
                             {"aOff", o.offs[0]},
                             {"bOff", o.offs[1]},
                             {"cOff", o.offs[2]},
                             {"M", M},
                             {"N", N},
                             {"K", K},
                             {"sAm", sA[0]},
                             {"sAk", sA[1]},
                             {"sBk", sB[0]},
                             {"sBn", sB[1]},
                             {"alpha", o.alpha},
                             {"beta", o.beta},
                             {"ldc", o.ldc ? o.ldc : N},
                             {"bInner", b.inner},
                             {"aSO", b.a[0]},
                             {"aSI", b.a[1]},
                             {"bSO", b.b[0]},
                             {"bSI", b.b[1]},
                             {"cSO", b.c[0]},
                             {"cSI", b.c[1]},
                             {"causal", o.causal}});
}

std::unique_ptr<MatMul> make_matmul(Device& dev, MatMulKind kind, bool a_k_contig, bool b_n_contig) {
    switch (kind) {
    case MatMulKind::Tiled:
        return std::make_unique<TiledMatMul>(dev, a_k_contig, b_n_contig);
    }
    return nullptr;
}

}  // namespace hne::shaders
