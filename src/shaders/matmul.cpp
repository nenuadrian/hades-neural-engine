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
    if (name == "mixed") return MatMulKind::Mixed;
    throw std::invalid_argument("unknown matrix product '" + name + "', expected tiled, coop or mixed");
}

std::string to_string(MatMulKind kind) {
    switch (kind) {
    case MatMulKind::Tiled:
        return "tiled";
    case MatMulKind::Coop:
        return "coop";
    case MatMulKind::Mixed:
        return "mixed";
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

// ── Mixed precision ─────────────────────────────────────────────────────────

namespace {

// Kernel configurations (BM, BN, SGM, SGN, BK) in order of preference, each with the number of threadgroups a call
// must reach for it to be chosen, from tune_mixed.py of the shaders project and timings of the GPT-2 shapes on an
// RTX 4090 (128 streaming multiprocessors). The TN products (A stored with M contiguous) have their own plans.
constexpr uint32_t kSMs = 128;
using Plan = std::vector<std::pair<std::array<uint32_t, 5>, uint32_t>>;

Plan with_small(Plan p) {
    const Plan small = {{{64, 32, 2, 1, 32}, 0}, {{32, 32, 2, 2, 32}, 0}, {{16, 16, 1, 1, 32}, 0}};
    p.insert(p.end(), small.begin(), small.end());
    return p;
}

const Plan& plan_for(bool cuda, bool tn) {
    static const Plan vulkan = with_small({{{128, 128, 2, 2, 16}, 3 * kSMs},
                                           {{64, 128, 2, 2, 32}, kSMs},
                                           {{128, 64, 2, 2, 16}, kSMs},
                                           {{64, 64, 2, 2, 32}, 0}});
    static const Plan vulkan_tn =
        with_small({{{128, 128, 2, 2, 16}, 3 * kSMs}, {{128, 64, 2, 2, 16}, kSMs}, {{64, 64, 2, 2, 32}, 0}});
    static const Plan cuda_plan = with_small({{{128, 128, 4, 2, 32}, kSMs / 2}, {{64, 64, 2, 2, 32}, 0}});
    static const Plan cuda_tn =
        with_small({{{128, 128, 2, 2, 16}, kSMs}, {{128, 128, 4, 2, 32}, kSMs / 2}, {{64, 64, 2, 2, 32}, 0}});
    return cuda ? (tn ? cuda_tn : cuda_plan) : (tn ? vulkan_tn : vulkan);
}

}  // namespace

MixedMatMul::MixedMatMul(Device& dev, bool a_k_contig, bool b_n_contig)
    : dev_(dev), a_kc_(a_k_contig ? 1 : 0), b_nc_(b_n_contig ? 1 : 0), cuda_(dev.backend() == Backend::CUDA) {
    if (dev.backend() == Backend::Metal) {
        throw std::invalid_argument("MixedMatMul runs on NVIDIA GPUs through CUDA or Vulkan, use coop on Metal");
    }
    plan_ = plan_for(cuda_, !a_k_contig && b_n_contig);
    // Groupshared orientation: K contiguous for both on CUDA, where Slang loads column-major A and row-major B
    // fragments slowly, and the device-memory layout on Vulkan.
    smem_kc_ = cuda_ ? std::array<int, 2>{1, 1} : std::array<int, 2>{a_kc_, 1 - b_nc_};
    // The NVIDIA Vulkan driver converts fp32 to bf16 by truncation, and the kernel then rounds to nearest even.
    rne_ = cuda_ ? 0 : 1;
    // Entry-point parameters on CUDA, where they give faster code, and globals on Vulkan.
    entry_ = cuda_ ? 1 : 0;
}

Kernel MixedMatMul::kernel(const Config& c) {
    if (auto it = kernels_.find(c); it != kernels_.end()) {
        return it->second;
    }
    auto [BM, BN, SGM, SGN, BK] = c;
    // Groupshared row padding that avoids bank conflicts in the fragment loads of each device type.
    uint32_t pad = cuda_ ? (16 + 32 - BK % 32) % 32 : 8;
    uint32_t a = smem_kc_[0] ? BM * (BK + pad) : BK * (BM + pad);
    uint32_t b = smem_kc_[1] ? BN * (BK + pad) : BK * (BN + pad);
    if (2 * 2 * (a + b) > 48 * 1024) {
        throw std::invalid_argument("MixedMatMul configuration needs more than 48 KB of groupshared memory");
    }
    auto s = [](auto v) { return std::to_string(v); };
    std::string src = fill_template(dev_.read_source("matmul_mixed.slang.in"), {{"BM", s(BM)},
                                                                                {"BN", s(BN)},
                                                                                {"BK", s(BK)},
                                                                                {"SGM", s(SGM)},
                                                                                {"SGN", s(SGN)},
                                                                                {"A_KC", s(a_kc_)},
                                                                                {"B_NC", s(b_nc_)},
                                                                                {"AS_KC", s(smem_kc_[0])},
                                                                                {"BS_KC", s(smem_kc_[1])},
                                                                                {"PAD_A", s(pad)},
                                                                                {"PAD_B", s(pad)},
                                                                                {"ELEM", "BFloat16"},
                                                                                {"RNE", s(rne_)},
                                                                                {"ENTRY", s(entry_)}});
    std::string name = "matmul_mixed_bf16_" + s(BM) + "x" + s(BN) + "x" + s(BK) + "_" + s(SGM) + "x" + s(SGN) + "_" +
                       s(a_kc_) + s(b_nc_) + "_s" + s(smem_kc_[0]) + s(smem_kc_[1]) + "_p" + s(pad) + "_r" + s(rne_) +
                       "_e" + s(entry_);
    Kernel k = dev_.kernel_from_source(name, src, "matmul_mixed");
    kernels_[c] = k;
    return k;
}

MixedMatMul::Config MixedMatMul::pick(uint32_t M, uint32_t N, uint32_t nb) const {
    std::vector<std::pair<Config, uint32_t>> fits;
    for (const auto& [c, need] : plan_) {
        if (c[0] <= std::max(M, 16u) && c[1] <= std::max(N, 16u)) {
            fits.emplace_back(c, need);
        }
    }
    if (fits.empty()) {
        fits.push_back(plan_.back());
    }
    for (const auto& [c, need] : fits) {
        if (ceil_div(M, c[0]) * ceil_div(N, c[1]) * nb >= need) {
            return c;
        }
    }
    return fits.back().first;
}

void MixedMatMul::operator()(Encoder& enc, const Buffer& A, const Buffer& B, const Buffer& C, uint32_t M, uint32_t N,
                             uint32_t K, Strides sA, Strides sB, const GemmOptions& o) {
    uint32_t ldc = o.ldc ? o.ldc : N;
    const Batch& b = o.batch;
    bool aligned = o.offs[2] % 4 == 0 && ldc % 4 == 0 && b.c[0] % 4 == 0 && b.c[1] % 4 == 0;
    if (o.alpha != 1.0f || (o.beta != 0.0f && o.beta != 1.0f) || M % 16 || N % 16 || !aligned) {
        ++fallbacks_;
        if (!fallback_) {
            fallback_ = std::make_unique<TiledMatMul>(dev_, a_kc_ == 1, b_nc_ == 1);
        }
        (*fallback_)(enc, A, B, C, M, N, K, sA, sB, o);
        return;
    }
    auto key = std::make_tuple(M, N, b.count);
    auto it = launches_.find(key);
    if (it == launches_.end()) {
        Config c = pick(M, N, b.count);
        uint32_t tm = ceil_div(M, c[0]), tn = ceil_div(N, c[1]);
        uint32_t m_fast = tm < tn ? 1 : 0;  // the dimension with fewer tiles goes on x, which the GPU walks first
        uint32_t x = m_fast ? tm : tn, y = m_fast ? tn : tm;
        it = launches_.emplace(key, Launch{kernel(c), {x, y, b.count}, m_fast}).first;
    }
    const Launch& l = it->second;
    l.kernel.dispatch_groups(enc, l.threads,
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
                              {"ldc", ldc},
                              {"beta", o.beta},
                              {"bInner", b.inner},
                              {"aSO", b.a[0]},
                              {"aSI", b.a[1]},
                              {"bSO", b.b[0]},
                              {"bSI", b.b[1]},
                              {"cSO", b.c[0]},
                              {"cSI", b.c[1]},
                              {"causal", o.causal},
                              {"mFast", l.m_fast}});
}

std::unique_ptr<MatMul> make_matmul(Device& dev, MatMulKind kind, bool a_k_contig, bool b_n_contig) {
    switch (kind) {
    case MatMulKind::Tiled:
        return std::make_unique<TiledMatMul>(dev, a_k_contig, b_n_contig);
    case MatMulKind::Coop:
        return std::make_unique<CoopMatMul>(dev, a_k_contig, b_n_contig);
    case MatMulKind::Mixed:
        return std::make_unique<MixedMatMul>(dev, a_k_contig, b_n_contig);
    }
    return nullptr;
}

}  // namespace hne::shaders
