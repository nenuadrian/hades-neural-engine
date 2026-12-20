#include <hne/shaders/gpt2.hpp>

#include <hne/shaders/data.hpp>

#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace hne::shaders {

namespace {

constexpr uint32_t kSubgroup = 32;  // row kernels give each row to one subgroup of this many lanes
constexpr uint32_t kChunk = 32;     // rows per partial sum in the column-sum kernels

const char* const kKernels[] = {
    "fill",           "encoder_forward",         "encoder_backward",
    "layernorm_forward", "layernorm_backward_inp", "layernorm_params_partial",
    "bias_partial",   "colsum_add",              "bias_add",
    "gelu_forward",   "gelu_backward",           "residual_forward",
    "attention_softmax", "attention_backward_softmax", "softmax_crossentropy_forward",
    "softmax_crossentropy_backward", "adamw",  "adamw_seg",
};

}  // namespace

// ── Parameter layout ────────────────────────────────────────────────────────

ParamLayout::ParamLayout(const std::vector<std::pair<std::string, std::vector<size_t>>>& shapes) {
    for (const auto& [name, shape] : shapes) {
        size_t size = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
        entries_.push_back({name, total_, shape, size});
        total_ += size;
    }
}

const ParamLayout::Entry& ParamLayout::at(std::string_view name) const {
    for (const auto& e : entries_) {
        if (e.name == name) return e;
    }
    throw std::out_of_range("no parameter named " + std::string(name));
}

size_t ParamLayout::offset(std::string_view name, uint32_t layer) const {
    const Entry& e = at(name);
    return e.offset + layer * (e.shape.size() > 1 ? e.size / e.shape[0] : 0);
}

ParamLayout gpt2_layout(const GPT2Config& c) {
    size_t V = c.V, T = c.maxT, L = c.L, C = c.C;
    return ParamLayout({{"wte", {V, C}},
                        {"wpe", {T, C}},
                        {"ln1w", {L, C}},
                        {"ln1b", {L, C}},
                        {"qkvw", {L, 3 * C, C}},
                        {"qkvb", {L, 3 * C}},
                        {"attprojw", {L, C, C}},
                        {"attprojb", {L, C}},
                        {"ln2w", {L, C}},
                        {"ln2b", {L, C}},
                        {"fcw", {L, 4 * C, C}},
                        {"fcb", {L, 4 * C}},
                        {"fcprojw", {L, C, 4 * C}},
                        {"fcprojb", {L, C}},
                        {"lnfw", {C}},
                        {"lnfb", {C}}});
}

std::vector<float> gpt2_init(const GPT2Config& cfg, uint64_t seed) {
    ParamLayout layout = gpt2_layout(cfg);
    std::vector<float> p(layout.total(), 0.0f);
    Rng rng(seed);
    for (const auto& e : layout.entries()) {
        float* x = p.data() + e.offset;
        if (e.name == "ln1w" || e.name == "ln2w" || e.name == "lnfw") {
            std::fill(x, x + e.size, 1.0f);
        } else if (e.name.ends_with("b")) {
            std::fill(x, x + e.size, 0.0f);
        } else {
            double std = (e.name == "attprojw" || e.name == "fcprojw") ? 0.02 / std::sqrt(2.0 * cfg.L) : 0.02;
            for (size_t i = 0; i < e.size; ++i) x[i] = static_cast<float>(rng.normal() * std);
        }
    }
    return p;
}

// ── Model ───────────────────────────────────────────────────────────────────

GPT2::GPT2(Device& dev, const GPT2Config& cfg, uint32_t B, uint32_t T, std::span<const float> params, MatMulKind mm)
    : dev_(dev), cfg_(cfg), B_(B), T_(T), layout_(gpt2_layout(cfg)) {
    if (params.size() != layout_.total()) {
        throw std::invalid_argument("GPT2: " + std::to_string(params.size()) + " parameters given, the config has " +
                                    std::to_string(layout_.total()));
    }
    p = dev.buffer(params);
    init(mm);
}

GPT2::GPT2(Device& dev, const GPT2Config& cfg, uint32_t B, uint32_t T, const Buffer& shared_params, MatMulKind mm)
    : dev_(dev), cfg_(cfg), B_(B), T_(T), layout_(gpt2_layout(cfg)) {
    p = shared_params;
    init(mm);
}

void GPT2::init(MatMulKind mm) {
    for (const char* name : kKernels) {
        k_[name] = dev_.kernel("gpt2", name);
    }
    mm_nt = make_matmul(dev_, mm, true, false);
    mm_nn = make_matmul(dev_, mm, true, true);
    mm_tn = make_matmul(dev_, mm, false, true);
    const size_t L = cfg_.L, C = cfg_.C, V = cfg_.V, NH = cfg_.NH, BT = size_t{B_} * T_, BTT = size_t{B_} * NH * T_ * T_;
    size_t n = layout_.total();
    g = dev_.buffer(n);
    m = dev_.buffer(n);
    v = dev_.buffer(n);
    tokens = dev_.buffer(BT);
    targets = dev_.buffer(BT);
    a = {{"encoded", dev_.buffer(BT * C)},     {"ln1", dev_.buffer(L * BT * C)},
         {"ln1_mean", dev_.buffer(L * BT)},    {"ln1_rstd", dev_.buffer(L * BT)},
         {"qkv", dev_.buffer(L * BT * 3 * C)}, {"att", dev_.buffer(L * BTT)},
         {"atty", dev_.buffer(L * BT * C)},    {"attproj", dev_.buffer(L * BT * C)},
         {"res2", dev_.buffer(L * BT * C)},    {"ln2", dev_.buffer(L * BT * C)},
         {"ln2_mean", dev_.buffer(L * BT)},    {"ln2_rstd", dev_.buffer(L * BT)},
         {"fch", dev_.buffer(L * BT * 4 * C)}, {"fch_gelu", dev_.buffer(L * BT * 4 * C)},
         {"fcproj", dev_.buffer(L * BT * C)},  {"res3", dev_.buffer(L * BT * C)},
         {"lnf", dev_.buffer(BT * C)},         {"lnf_mean", dev_.buffer(BT)},
         {"lnf_rstd", dev_.buffer(BT)},        {"logits", dev_.buffer(BT * V)},
         {"probs", dev_.buffer(BT * V)},       {"losses", dev_.buffer(BT)}};
    P_ = static_cast<uint32_t>((BT + kChunk - 1) / kChunk);
    d = {{"x", dev_.buffer(BT * C)},         {"ln", dev_.buffer(BT * C)},     {"atty", dev_.buffer(BT * C)},
         {"qkv", dev_.buffer(BT * 3 * C)},   {"fch", dev_.buffer(BT * 4 * C)}, {"att", dev_.buffer(BTT)},
         {"logits", dev_.buffer(BT * V)},    {"pw", dev_.buffer(P_ * 4 * C)}, {"pb", dev_.buffer(P_ * 4 * C)}};
}

const Kernel& GPT2::kernel(const std::string& name) {
    auto it = k_.find(name);
    if (it == k_.end()) {
        it = k_.emplace(name, dev_.kernel("gpt2", name)).first;
    }
    return it->second;
}

void GPT2::fill(Encoder& enc, const Buffer& buf, uint32_t off, uint32_t n, float value) {
    kernel("fill").dispatch(enc, n, {{"x", buf}, {"off", off}, {"n", n}, {"value", value}});
}

void GPT2::set_batch(std::span<const int32_t> tok, std::span<const int32_t> tgt) {
    dev_.upload(tokens, tok);
    dev_.upload(targets, tgt);
}

Batch GPT2::heads(std::array<uint32_t, 2> a_, std::array<uint32_t, 2> b_, std::array<uint32_t, 2> c_) const {
    return Batch{B_ * cfg_.NH, cfg_.NH, a_, b_, c_};
}

void GPT2::linear(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& inp, uint32_t inp_off,
                  std::string_view w, std::string_view b, uint32_t N, uint32_t IC, uint32_t OC, uint32_t layer) {
    (*mm_nt)(enc, inp, p, out, N, OC, IC, {IC, 1}, {1, IC}, {.offs = {inp_off, po(w, layer), out_off}});
    if (!b.empty()) {
        k_["bias_add"].dispatch(enc, N * OC, {{"out", out}, {"outOff", out_off}, {"p", p}, {"bOff", po(b, layer)},
                                              {"N", N}, {"OC", OC}});
    }
}

void GPT2::linear_backward(Encoder& enc, const Buffer& dinp, const Buffer& dout, uint32_t dout_off, const Buffer& inp,
                           uint32_t inp_off, std::string_view w, std::string_view b, uint32_t N, uint32_t IC,
                           uint32_t OC, uint32_t layer) {
    // dinp = dout W, dW += dout^T inp, db += colsum(dout)
    (*mm_nn)(enc, dout, p, dinp, N, IC, OC, {OC, 1}, {IC, 1}, {.offs = {dout_off, po(w, layer), 0}});
    (*mm_tn)(enc, dout, inp, g, OC, IC, N, {1, OC}, {IC, 1}, {.beta = 1.0f, .offs = {dout_off, inp_off, po(w, layer)}});
    if (!b.empty()) {
        k_["bias_partial"].dispatch(enc, OC * P_, {{"pb", d["pb"]}, {"dout", dout}, {"doutOff", dout_off}, {"N", N},
                                                   {"C", OC}, {"chunk", kChunk}, {"P", P_}});
        colsum(enc, d["pb"], po(b, layer), OC);
    }
}

void GPT2::colsum(Encoder& enc, const Buffer& part, uint32_t off, uint32_t C) {
    k_["colsum_add"].dispatch(enc, C, {{"g", g}, {"off", off}, {"part", part}, {"C", C}, {"P", P_}});
}

void GPT2::layernorm(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& mean, const Buffer& rstd,
                     uint32_t stat_off, const Buffer& inp, uint32_t inp_off, std::string_view w, std::string_view b,
                     uint32_t layer) {
    uint32_t N = B_ * T_, C = cfg_.C;
    k_["layernorm_forward"].dispatch(enc, N * kSubgroup,
                                     {{"out", out}, {"outOff", out_off}, {"mean", mean}, {"rstd", rstd},
                                      {"statOff", stat_off}, {"inp", inp}, {"inpOff", inp_off}, {"p", p},
                                      {"wOff", po(w, layer)}, {"bOff", po(b, layer)}, {"N", N}, {"C", C}});
}

void GPT2::layernorm_backward(Encoder& enc, const Buffer& dinp, float beta, const Buffer& dout, const Buffer& inp,
                              uint32_t inp_off, const Buffer& mean, const Buffer& rstd, uint32_t stat_off,
                              std::string_view w, std::string_view b, uint32_t layer) {
    uint32_t N = B_ * T_, C = cfg_.C;
    k_["layernorm_backward_inp"].dispatch(
        enc, N * kSubgroup,
        {{"dinp", dinp}, {"dinpOff", 0}, {"beta", beta}, {"p", p}, {"wOff", po(w, layer)}, {"dout", dout},
         {"doutOff", 0}, {"inp", inp}, {"inpOff", inp_off}, {"mean", mean}, {"rstd", rstd}, {"statOff", stat_off},
         {"N", N}, {"C", C}});
    k_["layernorm_params_partial"].dispatch(
        enc, C * P_,
        {{"pw", d["pw"]}, {"pb", d["pb"]}, {"chunk", kChunk}, {"P", P_}, {"dout", dout}, {"doutOff", 0},
         {"inp", inp}, {"inpOff", inp_off}, {"mean", mean}, {"rstd", rstd}, {"statOff", stat_off}, {"N", N},
         {"C", C}});
    colsum(enc, d["pw"], po(w, layer), C);
    colsum(enc, d["pb"], po(b, layer), C);
}

void GPT2::attention_forward(Encoder& enc, uint32_t l) {
    uint32_t B = B_, T = T_, C = cfg_.C, NH = cfg_.NH, hs = C / NH;
    uint32_t o1 = l * B * T * C, o3 = l * B * T * 3 * C, oa = l * B * NH * T * T;
    std::array<uint32_t, 2> qkv{T * 3 * C, hs}, att{NH * T * T, T * T}, y{T * C, hs};
    float scale = 1.0f / std::sqrt(static_cast<float>(hs));
    // S = Q K^T, skipping the tiles above the diagonal
    (*mm_nt)(enc, a["qkv"], a["qkv"], a["att"], T, T, hs, {3 * C, 1}, {1, 3 * C},
             {.offs = {o3, o3 + C, oa}, .ldc = T, .batch = heads(qkv, qkv, att), .causal = 1});
    k_["attention_softmax"].dispatch(enc, B * NH * T * kSubgroup, {{"att", a["att"]}, {"attOff", oa},
                                                                   {"rows", B * NH * T}, {"T", T}, {"scale", scale}});
    // Y = P V, with P lower triangular
    (*mm_nn)(enc, a["att"], a["qkv"], a["atty"], T, hs, T, {T, 1}, {3 * C, 1},
             {.offs = {oa, o3 + 2 * C, o1}, .ldc = C, .batch = heads(att, qkv, y), .causal = 2});
}

void GPT2::attention_backward(Encoder& enc, uint32_t l) {
    uint32_t B = B_, T = T_, C = cfg_.C, NH = cfg_.NH, hs = C / NH;
    uint32_t o3 = l * B * T * 3 * C, oa = l * B * NH * T * T;
    std::array<uint32_t, 2> qkv{T * 3 * C, hs}, att{NH * T * T, T * T}, y{T * C, hs};
    float scale = 1.0f / std::sqrt(static_cast<float>(hs));
    // dP = dY V^T, then dS = scale * P * (dP - rowsum(P * dP))
    (*mm_nt)(enc, d["atty"], a["qkv"], d["att"], T, T, hs, {C, 1}, {1, 3 * C},
             {.offs = {0, o3 + 2 * C, 0}, .ldc = T, .batch = heads(y, qkv, att), .causal = 1});
    k_["attention_backward_softmax"].dispatch(enc, B * NH * T * kSubgroup,
                                              {{"datt", d["att"]}, {"dattOff", 0}, {"att", a["att"]}, {"attOff", oa},
                                               {"rows", B * NH * T}, {"T", T}, {"scale", scale}});
    // dQ = dS K, dK = dS^T Q and dV = P^T dY, written into their thirds of dqkv
    (*mm_nn)(enc, d["att"], a["qkv"], d["qkv"], T, hs, T, {T, 1}, {3 * C, 1},
             {.offs = {0, o3 + C, 0}, .ldc = 3 * C, .batch = heads(att, qkv, qkv), .causal = 2});
    (*mm_tn)(enc, d["att"], a["qkv"], d["qkv"], T, hs, T, {1, T}, {3 * C, 1},
             {.offs = {0, o3, C}, .ldc = 3 * C, .batch = heads(att, qkv, qkv), .causal = 3});
    (*mm_tn)(enc, a["att"], d["atty"], d["qkv"], T, hs, T, {1, T}, {C, 1},
             {.offs = {oa, 0, 2 * C}, .ldc = 3 * C, .batch = heads(att, y, qkv), .causal = 3});
}

void GPT2::forward(Encoder& enc) {
    embed_forward(enc);
    blocks_forward(enc);
    head_forward(enc);
}

void GPT2::embed_forward(Encoder& enc) {
    uint32_t C = cfg_.C, BT = B_ * T_;
    k_["encoder_forward"].dispatch(enc, BT * C, {{"out", a["encoded"]}, {"p", p}, {"tokens", tokens},
                                                 {"wteOff", po("wte")}, {"wpeOff", po("wpe")}, {"BT", BT}, {"T", T_},
                                                 {"C", C}});
}

void GPT2::blocks_forward(Encoder& enc) {
    uint32_t C = cfg_.C, BT = B_ * T_;
    for (uint32_t l = 0; l < cfg_.L; ++l) {
        const Buffer& xbuf = l == 0 ? a["encoded"] : a["res3"];
        uint32_t xoff = l == 0 ? 0 : (l - 1) * BT * C;
        uint32_t o1 = l * BT * C, o3 = l * BT * 3 * C, o4 = l * BT * 4 * C, os = l * BT;
        layernorm(enc, a["ln1"], o1, a["ln1_mean"], a["ln1_rstd"], os, xbuf, xoff, "ln1w", "ln1b", l);
        linear(enc, a["qkv"], o3, a["ln1"], o1, "qkvw", "qkvb", BT, C, 3 * C, l);
        attention_forward(enc, l);
        linear(enc, a["attproj"], o1, a["atty"], o1, "attprojw", "attprojb", BT, C, C, l);
        k_["residual_forward"].dispatch(enc, BT * C, {{"out", a["res2"]}, {"outOff", o1}, {"a", xbuf}, {"aOff", xoff},
                                                      {"b", a["attproj"]}, {"bOff", o1}, {"n", BT * C}});
        layernorm(enc, a["ln2"], o1, a["ln2_mean"], a["ln2_rstd"], os, a["res2"], o1, "ln2w", "ln2b", l);
        linear(enc, a["fch"], o4, a["ln2"], o1, "fcw", "fcb", BT, C, 4 * C, l);
        k_["gelu_forward"].dispatch(enc, BT * 4 * C, {{"out", a["fch_gelu"]}, {"outOff", o4}, {"inp", a["fch"]},
                                                      {"inpOff", o4}, {"n", BT * 4 * C}});
        linear(enc, a["fcproj"], o1, a["fch_gelu"], o4, "fcprojw", "fcprojb", BT, 4 * C, C, l);
        k_["residual_forward"].dispatch(enc, BT * C, {{"out", a["res3"]}, {"outOff", o1}, {"a", a["res2"]},
                                                      {"aOff", o1}, {"b", a["fcproj"]}, {"bOff", o1}, {"n", BT * C}});
    }
}

void GPT2::head_forward(Encoder& enc) {
    uint32_t BT = B_ * T_, last = (cfg_.L - 1) * BT * cfg_.C;
    layernorm(enc, a["lnf"], 0, a["lnf_mean"], a["lnf_rstd"], 0, a["res3"], last, "lnfw", "lnfb");
    linear(enc, a["logits"], 0, a["lnf"], 0, "wte", "", BT, cfg_.C, cfg_.V);
    loss_forward(enc);
}

void GPT2::loss_forward(Encoder& enc) {
    uint32_t BT = B_ * T_;
    k_["softmax_crossentropy_forward"].dispatch(enc, BT * kSubgroup,
                                                {{"probs", a["probs"]}, {"logits", a["logits"]},
                                                 {"losses", a["losses"]}, {"targets", targets}, {"BT", BT},
                                                 {"V", cfg_.V}, {"Vr", cfg_.vocab()}});
}

void GPT2::backward(Encoder& enc) {
    fill(enc, g, 0, static_cast<uint32_t>(layout_.total()), 0.0f);
    loss_backward(enc);
    head_backward(enc);
    blocks_backward(enc);
    embed_backward(enc);
}

void GPT2::loss_backward(Encoder& enc) {
    uint32_t BT = B_ * T_;
    k_["softmax_crossentropy_backward"].dispatch(enc, BT * cfg_.V,
                                                 {{"dlogits", d["logits"]}, {"probs", a["probs"]},
                                                  {"targets", targets}, {"BT", BT}, {"V", cfg_.V},
                                                  {"dloss", 1.0f / static_cast<float>(BT)}});
}

void GPT2::head_backward(Encoder& enc) {
    uint32_t BT = B_ * T_, last = (cfg_.L - 1) * BT * cfg_.C;
    linear_backward(enc, d["ln"], d["logits"], 0, a["lnf"], 0, "wte", "", BT, cfg_.C, cfg_.V);
    layernorm_backward(enc, d["x"], 0.0f, d["ln"], a["res3"], last, a["lnf_mean"], a["lnf_rstd"], 0, "lnfw", "lnfb");
}

void GPT2::blocks_backward(Encoder& enc) {
    uint32_t C = cfg_.C, BT = B_ * T_;
    for (uint32_t l = cfg_.L; l-- > 0;) {
        const Buffer& xbuf = l == 0 ? a["encoded"] : a["res3"];
        uint32_t xoff = l == 0 ? 0 : (l - 1) * BT * C;
        uint32_t o1 = l * BT * C, o4 = l * BT * 4 * C, os = l * BT;
        // MLP block, with d["x"] holding the gradient of the block output
        linear_backward(enc, d["fch"], d["x"], 0, a["fch_gelu"], o4, "fcprojw", "fcprojb", BT, 4 * C, C, l);
        k_["gelu_backward"].dispatch(enc, BT * 4 * C, {{"dinp", d["fch"]}, {"dinpOff", 0}, {"inp", a["fch"]},
                                                       {"inpOff", o4}, {"dout", d["fch"]}, {"doutOff", 0},
                                                       {"n", BT * 4 * C}});
        linear_backward(enc, d["ln"], d["fch"], 0, a["ln2"], o1, "fcw", "fcb", BT, C, 4 * C, l);
        layernorm_backward(enc, d["x"], 1.0f, d["ln"], a["res2"], o1, a["ln2_mean"], a["ln2_rstd"], os, "ln2w",
                           "ln2b", l);
        // attention block, with d["x"] now holding the gradient of res2
        linear_backward(enc, d["atty"], d["x"], 0, a["atty"], o1, "attprojw", "attprojb", BT, C, C, l);
        attention_backward(enc, l);
        linear_backward(enc, d["ln"], d["qkv"], 0, a["ln1"], o1, "qkvw", "qkvb", BT, C, 3 * C, l);
        layernorm_backward(enc, d["x"], 1.0f, d["ln"], xbuf, xoff, a["ln1_mean"], a["ln1_rstd"], os, "ln1w", "ln1b",
                           l);
    }
}

void GPT2::embed_backward(Encoder& enc) {
    uint32_t C = cfg_.C, BT = B_ * T_;
    k_["encoder_backward"].dispatch(enc, BT * C, {{"g", g}, {"dout", d["x"]}, {"tokens", tokens},
                                                  {"wteOff", po("wte")}, {"wpeOff", po("wpe")}, {"BT", BT},
                                                  {"T", T_}, {"C", C}});
}

void GPT2::adamw(Encoder& enc, const AdamWParams& hp, const Ranges& ranges) {
    int t = ++step_;
    double bc1 = 1.0 - std::pow(hp.beta1, t);
    double bc2 = 1.0 - std::pow(hp.beta2, t);
    Ranges all = ranges.empty() ? Ranges{{0, layout_.total()}} : ranges;
    for (auto [off, n] : all) {
        k_["adamw"].dispatch(enc, static_cast<uint32_t>(n),
                             {{"p", p}, {"g", g}, {"m", m}, {"v", v}, {"off", off}, {"n", n}, {"lr", hp.lr},
                              {"beta1", hp.beta1}, {"beta2", hp.beta2}, {"eps", hp.eps}, {"wd", hp.wd}, {"bc1", bc1},
                              {"bc2", bc2}});
    }
}

void GPT2::adamw_seg(Encoder& enc, const AdamWParams& hp, const Ranges& ranges, uint32_t S) {
    Ranges all = ranges.empty() ? Ranges{{0, layout_.total()}} : ranges;
    size_t total = 0;
    for (auto [off, n] : all) total += (n + S - 1) / S;
    if (!vs_) vs_ = dev_.buffer(total);
    int t = ++step_;
    double bc1 = 1.0 - std::pow(hp.beta1, t);
    double bc2 = 1.0 - std::pow(hp.beta2, t);
    size_t vs_off = 0;
    for (auto [off, n] : all) {
        size_t k = (n + S - 1) / S;
        k_["adamw_seg"].dispatch(enc, static_cast<uint32_t>(k * kSubgroup),
                                 {{"p", p}, {"g", g}, {"m", m}, {"vs", vs_}, {"off", off}, {"n", n},
                                  {"vsOff", vs_off}, {"S", S}, {"lr", hp.lr}, {"beta1", hp.beta1},
                                  {"beta2", hp.beta2}, {"eps", hp.eps}, {"wd", hp.wd}, {"bc1", bc1}, {"bc2", bc2}});
        vs_off += k;
    }
}

void GPT2::train_step(const AdamWParams& hp) {
    dev_.run([&](Encoder& enc) {
        forward(enc);
        backward(enc);
        adamw(enc, hp);
    });
}

float GPT2::loss() {
    size_t BT = size_t{B_} * T_;
    std::vector<float> l = dev_.read(a["losses"], BT);
    double sum = 0.0;
    for (float x : l) sum += x;
    return static_cast<float>(sum / static_cast<double>(BT));
}

std::pair<std::vector<MuonGroup>, Ranges> gpt2_muon_groups(const GPT2& model) {
    const auto& c = model.config();
    const auto& lay = model.layout();
    std::vector<MuonGroup> groups = {{lay.at("qkvw").offset, 3 * c.L, c.C, c.C},
                                     {lay.at("attprojw").offset, c.L, c.C, c.C},
                                     {lay.at("fcw").offset, c.L, 4 * c.C, c.C},
                                     {lay.at("fcprojw").offset, c.L, c.C, 4 * c.C}};
    std::vector<MuonGroup> sorted = groups;
    std::sort(sorted.begin(), sorted.end(), [](auto& x, auto& y) { return x.offset < y.offset; });
    Ranges ranges;
    size_t pos = 0;
    for (const auto& gr : sorted) {
        if (gr.offset > pos) ranges.emplace_back(pos, gr.offset - pos);
        pos = gr.offset + size_t{gr.L} * gr.r * gr.c;
    }
    if (pos < lay.total()) ranges.emplace_back(pos, lay.total() - pos);
    return {groups, ranges};
}

// ── llm.c files ─────────────────────────────────────────────────────────────

namespace {

std::vector<int32_t> read_header(std::ifstream& in, const std::string& path) {
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<int32_t> h(256);
    in.read(reinterpret_cast<char*>(h.data()), 1024);
    if (!in) throw std::runtime_error(path + " is shorter than its header");
    return h;
}

template <class T>
std::vector<T> read_array(std::ifstream& in, size_t n, const std::string& path) {
    std::vector<T> x(n);
    in.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (!in) throw std::runtime_error(path + " ended early");
    return x;
}

}  // namespace

LlmcCheckpoint load_llmc_checkpoint(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    auto h = read_header(in, path);
    if (h[0] != 20240326 || h[1] != 3) throw std::runtime_error(path + " is not an fp32 llm.c checkpoint of version 3");
    LlmcCheckpoint ck;
    ck.cfg = GPT2Config{static_cast<uint32_t>(h[7]), static_cast<uint32_t>(h[2]), static_cast<uint32_t>(h[4]),
                        static_cast<uint32_t>(h[5]), static_cast<uint32_t>(h[6]), static_cast<uint32_t>(h[3])};
    ck.params = read_array<float>(in, gpt2_layout(ck.cfg).total(), path);
    return ck;
}

LlmcDebugState load_llmc_debug_state(const std::string& path, const GPT2Config& cfg, size_t n_params) {
    std::ifstream in(path, std::ios::binary);
    auto h = read_header(in, path);
    if (h[0] != 20240327 || h[1] != 2) throw std::runtime_error(path + " is not an llm.c debug state of version 2");
    LlmcDebugState s;
    s.B = static_cast<uint32_t>(h[2]);
    s.T = static_cast<uint32_t>(h[3]);
    size_t BT = size_t{s.B} * s.T;
    s.x = read_array<int32_t>(in, BT, path);
    s.y = read_array<int32_t>(in, BT, path);
    s.logits = read_array<float>(in, BT * cfg.vocab(), path);
    s.loss = read_array<float>(in, 1, path)[0];
    s.grads = read_array<float>(in, n_params, path);
    return s;
}

}  // namespace hne::shaders
