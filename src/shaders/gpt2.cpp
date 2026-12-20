#include <hne/shaders/gpt2.hpp>

#include <hne/shaders/data.hpp>

#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace hne::shaders {

namespace {

constexpr uint32_t kSubgroup = 32;  // row kernels give each row to one subgroup of this many lanes

const char* const kKernels[] = {
    "fill",         "encoder_forward",   "layernorm_forward", "bias_add",
    "gelu_forward", "residual_forward",  "attention_softmax", "softmax_crossentropy_forward",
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

void GPT2::layernorm(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& mean, const Buffer& rstd,
                     uint32_t stat_off, const Buffer& inp, uint32_t inp_off, std::string_view w, std::string_view b,
                     uint32_t layer) {
    uint32_t N = B_ * T_, C = cfg_.C;
    k_["layernorm_forward"].dispatch(enc, N * kSubgroup,
                                     {{"out", out}, {"outOff", out_off}, {"mean", mean}, {"rstd", rstd},
                                      {"statOff", stat_off}, {"inp", inp}, {"inpOff", inp_off}, {"p", p},
                                      {"wOff", po(w, layer)}, {"bOff", po(b, layer)}, {"N", N}, {"C", C}});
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

float GPT2::loss() {
    size_t BT = size_t{B_} * T_;
    std::vector<float> l = dev_.read(a["losses"], BT);
    double sum = 0.0;
    for (float x : l) sum += x;
    return static_cast<float>(sum / static_cast<double>(BT));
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
