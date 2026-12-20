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
    if (name == "coop") return MatMulKind::Coop;
    throw std::invalid_argument("unknown matrix product '" + name + "', expected tiled or coop");
}

std::string to_string(MatMulKind kind) {
    switch (kind) {
    case MatMulKind::Tiled:
        return "tiled";
    case MatMulKind::Coop:
        return "coop";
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

// ── Cooperative ─────────────────────────────────────────────────────────────

CoopMatMul::CoopMatMul(Device& dev, bool a_k_contig, bool b_n_contig)
    : dev_(dev), a_col_(a_k_contig ? 0 : 1), b_col_(b_n_contig ? 0 : 1) {}

Kernel CoopMatMul::kernel(uint32_t WM, uint32_t WN) {
    auto key = std::make_pair(WM, WN);
    if (auto it = kernels_.find(key); it != kernels_.end()) {
        return it->second;
    }
    auto s = [](auto v) { return std::to_string(v); };
    std::string src = fill_template(dev_.read_source("matmul_coop.slang.in"),
                                    {{"A_COL", s(a_col_)}, {"B_COL", s(b_col_)}, {"WM", s(WM)}, {"WN", s(WN)}});
    std::string name = "matmul_coop_" + s(a_col_) + s(b_col_) + "_" + s(WM) + s(WN);
    Kernel k = dev_.kernel_from_source(name, src, "matmul_coop");
    kernels_[key] = k;
    return k;
}

void CoopMatMul::operator()(Encoder& enc, const Buffer& A, const Buffer& B, const Buffer& C, uint32_t M, uint32_t N,
                            uint32_t K, Strides sA, Strides sB, const GemmOptions& o) {
    if (M % 32 || N % 32 || K % 8 || o.alpha != 1.0f || (o.beta != 0.0f && o.beta != 1.0f)) {
        throw std::invalid_argument("CoopMatMul needs M and N multiples of 32, K a multiple of 8, alpha 1 and beta 0 "
                                    "or 1, got M " +
                                    std::to_string(M) + " N " + std::to_string(N) + " K " + std::to_string(K));
    }
    uint32_t WM = M % 64 == 0 ? 2 : 1, WN = N % 64 == 0 ? 2 : 1;
    uint32_t lda = a_col_ ? sA[1] : sA[0];
    uint32_t ldb = b_col_ ? sB[1] : sB[0];
    const Batch& b = o.batch;
    kernel(WM, WN).dispatch_groups(enc, {N / (32 * WN), M / (32 * WM), b.count},
                                   {{"A", A},
                                    {"B", B},
                                    {"C", C},
                                    {"aOff", o.offs[0]},
                                    {"bOff", o.offs[1]},
                                    {"cOff", o.offs[2]},
                                    {"M", M},
                                    {"N", N},
                                    {"K", K},
                                    {"lda", lda},
                                    {"ldb", ldb},
                                    {"ldc", o.ldc ? o.ldc : N},
                                    {"beta", o.beta},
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
    case MatMulKind::Coop:
        return std::make_unique<CoopMatMul>(dev, a_k_contig, b_n_contig);
    }
    return nullptr;
}

}  // namespace hne::shaders
