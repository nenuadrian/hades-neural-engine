#include <hne/shaders/muon.hpp>

#include <hne/shaders/data.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hne::shaders {

namespace {

// nanochat/optim.py, for 5 iterations with safety factor 2e-2 and cushion 2
const double kPolarExpress[5][3] = {
    {8.156554524902461, -22.48329292557795, 15.878769915207462},
    {4.042929935166739, -2.808917465908714, 0.5000178451051316},
    {3.8916678022926607, -2.772484153217685, 0.5060648178503393},
    {3.285753657755655, -2.3681294933425376, 0.46449024233003106},
    {2.3465413258596377, -1.7097828382687081, 0.42323551169305323},
};

// The start vectors of the power iteration, one unit vector of c values per matrix, the same on all devices.
std::vector<float> power_start(uint32_t L, uint32_t c) {
    Rng rng(12345);
    std::vector<float> v(size_t{L} * c);
    for (uint32_t l = 0; l < L; ++l) {
        double norm = 0.0;
        std::vector<double> x(c);
        for (auto& e : x) norm += (e = rng.normal()) * e;
        norm = std::sqrt(norm);
        for (uint32_t i = 0; i < c; ++i) v[size_t{l} * c + i] = static_cast<float>(x[i] / norm);
    }
    return v;
}

}  // namespace

Muon::Muon(GPT2& model, std::vector<MuonGroup> groups, MuonParams hp)
    : Muon(model.device(), model.p, model.g, *model.mm_nt, *model.mm_nn, *model.mm_tn, std::move(groups), hp) {}

Muon::Muon(Device& dev, const Buffer& params, const Buffer& grads, MatMul& nt, MatMul& nn, MatMul& tn,
           std::vector<MuonGroup> groups, MuonParams hp)
    : dev_(dev), p_(params), g_(grads), nt_(nt), nn_(nn), tn_(tn), groups_(std::move(groups)), hp_(hp) {
    for (const auto& gr : groups_) {
        if (hp_.tile && (gr.r % *hp_.tile || gr.c % *hp_.tile)) {
            throw std::invalid_argument("Muon: tile " + std::to_string(*hp_.tile) + " does not divide the " +
                                        std::to_string(gr.r) + " x " + std::to_string(gr.c) + " matrices");
        }
        if (hp_.seg && gr.c % *hp_.seg) {
            throw std::invalid_argument("Muon: segment " + std::to_string(*hp_.seg) + " does not divide rows of " +
                                        std::to_string(gr.c));
        }
    }
    size_t big = 0, sq = 0, vec = 0, pyn = 0, pzn = 0;
    uint32_t maxL = 0;
    for (const auto& gr : groups_) {
        size_t L = gr.L, r = gr.r, c = gr.c;
        m_.push_back(dev_.buffer(L * r * c));
        v_.push_back(dev_.buffer(L * stats(gr.r, gr.c)));
        pv_.push_back(dev_.buffer(std::span<const float>(power_start(gr.L, gr.c))));
        big = std::max(big, L * r * c);
        sq = std::max(sq, L * std::min(r, c) * std::min(r, c));
        vec = std::max(vec, L * std::max({r, c, size_t{stats(gr.r, gr.c)}}));
        pyn = std::max(pyn, L * r);
        pzn = std::max(pzn, L * c);
        maxL = std::max(maxL, gr.L);
    }
    x_ = dev_.buffer(big);
    y_ = dev_.buffer(big);
    size_t sqn = std::max(sq, hp_.tile ? big : size_t{0});
    A_ = dev_.buffer(sqn);
    A2_ = dev_.buffer(sqn);
    P_ = dev_.buffer(sqn);
    rowss_ = dev_.buffer(vec);
    colss_ = dev_.buffer(vec);
    scale_ = dev_.buffer(vec);
    if (hp_.tile) tiless_ = dev_.buffer(big / (size_t{*hp_.tile} * *hp_.tile));
    py_ = dev_.buffer(pyn);
    pz_ = dev_.buffer(pzn);
    spec_ = dev_.buffer(maxL);
}

uint32_t Muon::stats(uint32_t r, uint32_t c) const { return hp_.seg ? r * c / *hp_.seg : std::max(r, c); }

const Kernel& Muon::k(const char* name) {
    auto it = kernels_.find(name);
    if (it == kernels_.end()) it = kernels_.emplace(name, dev_.kernel("muon", name)).first;
    return it->second;
}

const Buffer& Muon::polar_full(Encoder& enc, uint32_t L, uint32_t r, uint32_t c) {
    Buffer* X = &x_;
    Buffer* Y = &y_;
    bool tall = r > c;
    uint32_t s = tall ? c : r;
    std::array<uint32_t, 2> mats{r * c, 0}, sqs{s * s, 0};
    for (int i = 0; i < hp_.ns_steps; ++i) {
        double a = kPolarExpress[i][0], b = kPolarExpress[i][1], cc = kPolarExpress[i][2];
        if (tall) {  // A = X^T X
            tn_(enc, *X, *X, A_, c, c, r, {1, c}, {c, 1}, {.batch = {L, 1, mats, mats, sqs}});
        } else {  // A = X X^T
            nt_(enc, *X, *X, A_, r, r, c, {c, 1}, {1, c}, {.batch = {L, 1, mats, mats, sqs}});
        }
        nn_(enc, A_, A_, A2_, s, s, s, {s, 1}, {s, 1}, {.batch = {L, 1, sqs, sqs, sqs}});
        k("polar_poly").dispatch(enc, L * s * s, {{"P", P_}, {"A", A_}, {"A2", A2_}, {"L", L}, {"s", s}, {"a", a},
                                                  {"b", b}, {"c", cc}});
        if (tall) {  // X <- X (a I + b A + c A^2)
            nn_(enc, *X, P_, *Y, r, c, c, {c, 1}, {c, 1}, {.batch = {L, 1, mats, sqs, mats}});
        } else {  // X <- (a I + b A + c A^2) X
            nn_(enc, P_, *X, *Y, r, c, r, {r, 1}, {c, 1}, {.batch = {L, 1, sqs, mats, mats}});
        }
        std::swap(X, Y);
    }
    return *X;
}

const Buffer& Muon::polar_tiles(Encoder& enc, uint32_t L, uint32_t r, uint32_t c) {
    uint32_t T = *hp_.tile, n = L * r * c, per = c / T, tiles = n / (T * T);
    Buffer* X = &x_;
    Buffer* Y = &y_;
    k("tile_sumsq").dispatch(enc, tiles * 32, {{"x", *X}, {"out", tiless_}, {"tiles", tiles}, {"T", T}, {"c", c}});
    k("tile_scale").dispatch(enc, n, {{"x", *X}, {"tiless", tiless_}, {"n", n}, {"T", T}, {"c", c}});
    std::array<uint32_t, 2> inplace{T * c, T};    // tile z of the stack starts at (z / per) T c + (z % per) T
    std::array<uint32_t, 2> own{per * T * T, T * T};  // and its square products at z T T
    std::array<uint32_t, 2> flat{T * T, 0};
    for (int i = 0; i < hp_.ns_steps; ++i) {
        double a = kPolarExpress[i][0], b = kPolarExpress[i][1], cc = kPolarExpress[i][2];
        nt_(enc, *X, *X, A_, T, T, T, {c, 1}, {1, c}, {.ldc = T, .batch = {tiles, per, inplace, inplace, own}});
        nn_(enc, A_, A_, A2_, T, T, T, {T, 1}, {T, 1}, {.batch = {tiles, 1, flat, flat, flat}});
        k("polar_poly").dispatch(enc, n, {{"P", P_}, {"A", A_}, {"A2", A2_}, {"L", tiles}, {"s", T}, {"a", a},
                                          {"b", b}, {"c", cc}});
        nn_(enc, P_, *X, *Y, T, T, T, {T, 1}, {c, 1}, {.ldc = c, .batch = {tiles, per, own, inplace, inplace}});
        std::swap(X, Y);
    }
    return *X;
}

void Muon::step(Encoder& enc, double lr_scale) {
    bool full = !hp_.tile || (hp_.period > 0 && t_ % hp_.period == 0);
    ++t_;
    for (size_t gi = 0; gi < groups_.size(); ++gi) {
        const MuonGroup& gr = groups_[gi];
        uint32_t L = gr.L, r = gr.r, c = gr.c, n = L * r * c, off = static_cast<uint32_t>(gr.offset);
        k("muon_momentum").dispatch(enc, n, {{"g", g_}, {"gOff", off}, {"m", m_[gi]}, {"x", x_}, {"n", n},
                                             {"mu", hp_.momentum}});
        k("row_sumsq").dispatch(enc, L * r * 32, {{"x", x_}, {"out", rowss_}, {"rows", L * r}, {"c", c}});
        k("muoneq_scales").dispatch(enc, L * 32, {{"rowss", rowss_}, {"scale", scale_}, {"L", L}, {"r", r}});
        k("scale_rows").dispatch(enc, n, {{"x", x_}, {"scale", scale_}, {"rows", L * r}, {"c", c}});
        const Buffer& X = full ? polar_full(enc, L, r, c) : polar_tiles(enc, L, r, c);
        bool by_spec = !full && hp_.spectral_tile_scale;
        if (by_spec) {  // the largest singular value of each assembled matrix, shared across its tiles
            for (int i = 0; i < hp_.power_iters; ++i) {
                k("matvec_rows").dispatch(enc, L * r * 32, {{"x", X}, {"v", pv_[gi]}, {"y", py_}, {"rows", L * r},
                                                            {"r", r}, {"c", c}});
                k("matvec_cols").dispatch(enc, L * c, {{"x", X}, {"y", py_}, {"z", pz_}, {"L", L}, {"r", r},
                                                       {"c", c}});
                k("power_step").dispatch(enc, L * 32, {{"z", pz_}, {"v", pv_[gi]}, {"spec", spec_}, {"L", L},
                                                       {"c", c}});
            }
        }
        const Buffer* stats_buf;
        uint32_t nvec, size, by_row, seg;
        if (hp_.seg) {  // one second moment per segment of a row
            uint32_t S = *hp_.seg;
            k("row_sumsq").dispatch(enc, n / S * 32, {{"x", X}, {"out", rowss_}, {"rows", n / S}, {"c", S}});
            stats_buf = &rowss_, nvec = r * c / S, size = S, by_row = 1, seg = S;
        } else if (r >= c) {  // one per row
            k("row_sumsq").dispatch(enc, L * r * 32, {{"x", X}, {"out", rowss_}, {"rows", L * r}, {"c", c}});
            stats_buf = &rowss_, nvec = r, size = c, by_row = 1, seg = c;
        } else {  // one per column
            k("col_sumsq").dispatch(enc, L * c, {{"x", X}, {"out", colss_}, {"L", L}, {"r", r}, {"c", c}});
            stats_buf = &colss_, nvec = c, size = r, by_row = 0, seg = c;
        }
        k("normuon_scales").dispatch(enc, L * 32, {{"stats", *stats_buf}, {"v", v_[gi]}, {"scale", scale_}, {"L", L},
                                                   {"n", nvec}, {"size", size},
                                                   {"targetNorm", std::sqrt(static_cast<double>(std::min(r, c)))},
                                                   {"beta2", hp_.beta2}, {"spec", spec_}, {"bySpec", by_spec ? 1 : 0}});
        double lr = hp_.lr * lr_scale * std::sqrt(std::max(1.0, static_cast<double>(r) / c));
        k("muon_update").dispatch(enc, n, {{"p", p_}, {"pOff", off}, {"x", X}, {"scale", scale_}, {"L", L}, {"r", r},
                                           {"c", c}, {"byRow", by_row}, {"seg", seg}, {"lr", lr}, {"wd", hp_.wd}});
    }
}

}  // namespace hne::shaders
