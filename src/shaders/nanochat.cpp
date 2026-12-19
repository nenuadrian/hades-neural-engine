#include <hne/shaders/nanochat.hpp>

#include <hne/shaders/data.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>

namespace hne::shaders {

namespace {

constexpr uint32_t kSubgroup = 32;

}  // namespace

ParamLayout nanochat_layout(const NanoChatConfig& c) {
    size_t V = c.V, L = c.L, C = c.C;
    return ParamLayout({{"wte", {V, C}},
                        {"qkvw", {L, 3 * C, C}},
                        {"attprojw", {L, C, C}},
                        {"fcw", {L, 4 * C, C}},
                        {"fcprojw", {L, C, 4 * C}},
                        {"lm_head", {V, C}}});
}

std::vector<float> nanochat_init(const NanoChatConfig& cfg, uint64_t seed) {
    ParamLayout layout = nanochat_layout(cfg);
    std::vector<float> p(layout.total(), 0.0f);
    Rng rng(seed);
    double s = std::sqrt(3.0) / std::sqrt(static_cast<double>(cfg.C));  // uniform bound with std 1 / sqrt(C)
    auto normal = [&](const char* name, double std) {
        const auto& e = layout.at(name);
        for (size_t i = 0; i < e.size; ++i) p[e.offset + i] = static_cast<float>(rng.normal() * std);
    };
    auto uniform = [&](const char* name, double bound) {
        const auto& e = layout.at(name);
        for (size_t i = 0; i < e.size; ++i) p[e.offset + i] = static_cast<float>((2.0 * rng.uniform() - 1.0) * bound);
    };
    normal("wte", 0.8);
    normal("lm_head", 0.001);
    uniform("qkvw", s);
    uniform("fcw", 0.4 * s);
    return p;  // attprojw and fcprojw stay at zero
}

NanoChat::NanoChat(Device& dev, const NanoChatConfig& cfg, uint32_t B, uint32_t T, std::span<const float> params,
                   MatMulKind mm)
    : dev_(dev), cfg_(cfg), B_(B), T_(T), layout_(nanochat_layout(cfg)) {
    if (params.size() != layout_.total()) {
        throw std::invalid_argument("NanoChat: " + std::to_string(params.size()) + " parameters given, the config has " +
                                    std::to_string(layout_.total()));
    }
    p = dev.buffer(params);
    init(mm);
}

NanoChat::NanoChat(Device& dev, const NanoChatConfig& cfg, uint32_t B, uint32_t T, const Buffer& shared_params,
                   MatMulKind mm)
    : dev_(dev), cfg_(cfg), B_(B), T_(T), layout_(nanochat_layout(cfg)) {
    p = shared_params;
    init(mm);
}

void NanoChat::init(MatMulKind mm) {
    if (cfg_.C % cfg_.NH || cfg_.head_dim() % 2) {
        throw std::invalid_argument("NanoChat: C must split into heads of an even size");
    }
    mm_nt = make_matmul(dev_, mm, true, false);
    mm_nn = make_matmul(dev_, mm, true, true);
    mm_tn = make_matmul(dev_, mm, false, true);
    const size_t L = cfg_.L, C = cfg_.C, V = cfg_.V, NH = cfg_.NH, BT = size_t{B_} * T_;
    const size_t BTT = size_t{B_} * NH * T_ * T_;
    size_t n = layout_.total();
    g = dev_.buffer(n);
    m = dev_.buffer(n);
    v = dev_.buffer(n);
    tokens = dev_.buffer(BT);
    targets = dev_.buffer(BT);
    a = {{"emb", dev_.buffer(BT * C)},        {"rstd_e", dev_.buffer(BT)},
         {"res", dev_.buffer((L + 1) * BT * C)}, {"h1", dev_.buffer(L * BT * C)},
         {"rstd1", dev_.buffer(L * BT)},      {"q", dev_.buffer(L * BT * C)},
         {"k", dev_.buffer(L * BT * C)},      {"v", dev_.buffer(L * BT * C)},
         {"qn", dev_.buffer(L * BT * C)},     {"kn", dev_.buffer(L * BT * C)},
         {"rstd_q", dev_.buffer(L * BT * NH)}, {"rstd_k", dev_.buffer(L * BT * NH)},
         {"att", dev_.buffer(L * BTT)},       {"y", dev_.buffer(L * BT * C)},
         {"res2", dev_.buffer(L * BT * C)},   {"h2", dev_.buffer(L * BT * C)},
         {"rstd2", dev_.buffer(L * BT)},      {"f", dev_.buffer(L * BT * 4 * C)},
         {"r", dev_.buffer(L * BT * 4 * C)},  {"proj", dev_.buffer(BT * C)},
         {"xf", dev_.buffer(BT * C)},         {"rstd_f", dev_.buffer(BT)},
         {"logits", dev_.buffer(BT * V)},     {"probs", dev_.buffer(BT * V)},
         {"losses", dev_.buffer(BT)}};
    d = {{"x", dev_.buffer(BT * C)},      {"xf", dev_.buffer(BT * C)},  {"h", dev_.buffer(BT * C)},
         {"r", dev_.buffer(BT * 4 * C)},  {"y", dev_.buffer(BT * C)},   {"q", dev_.buffer(BT * C)},
         {"k", dev_.buffer(BT * C)},      {"v", dev_.buffer(BT * C)},   {"att", dev_.buffer(BTT)},
         {"emb", dev_.buffer(BT * C)},    {"logits", dev_.buffer(BT * V)}};

    // The rotary table of nanochat's _precompute_rotary_embeddings, computed in fp32.
    uint32_t hh = cfg_.head_dim() / 2;
    std::vector<float> rope(2 * size_t{cfg_.maxT} * hh);
    for (uint32_t t = 0; t < cfg_.maxT; ++t) {
        for (uint32_t i = 0; i < hh; ++i) {
            float channel = static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim());
            float inv = 1.0f / std::pow(static_cast<float>(cfg_.rope_base), channel);
            float freq = static_cast<float>(t) * inv;
            rope[size_t{t} * hh + i] = std::cos(freq);
            rope[size_t{cfg_.maxT} * hh + size_t{t} * hh + i] = std::sin(freq);
        }
    }
    rope_ = dev_.buffer(std::span<const float>(rope));
}

const Kernel& NanoChat::gk(const std::string& name) {
    auto key = "gpt2:" + name;
    auto it = k_.find(key);
    if (it == k_.end()) it = k_.emplace(key, dev_.kernel("gpt2", name)).first;
    return it->second;
}

const Kernel& NanoChat::nk(const std::string& name) {
    auto key = "nanochat:" + name;
    auto it = k_.find(key);
    if (it == k_.end()) it = k_.emplace(key, dev_.kernel("nanochat", name)).first;
    return it->second;
}

void NanoChat::set_batch(std::span<const int32_t> tok, std::span<const int32_t> tgt) {
    dev_.upload(tokens, tok);
    dev_.upload(targets, tgt);
}

void NanoChat::linear(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& inp, uint32_t inp_off,
                      uint32_t w_off, uint32_t N, uint32_t IC, uint32_t OC) {
    (*mm_nt)(enc, inp, p, out, N, OC, IC, {IC, 1}, {1, IC}, {.offs = {inp_off, w_off, out_off}});
}

void NanoChat::linear_backward(Encoder& enc, const Buffer& dinp, float beta, const Buffer& dout, uint32_t dout_off,
                               const Buffer& inp, uint32_t inp_off, uint32_t w_off, uint32_t N, uint32_t IC,
                               uint32_t OC) {
    // dinp = beta dinp + dout W, dW += dout^T inp
    (*mm_nn)(enc, dout, p, dinp, N, IC, OC, {OC, 1}, {IC, 1}, {.beta = beta, .offs = {dout_off, w_off, 0}});
    (*mm_tn)(enc, dout, inp, g, OC, IC, N, {1, OC}, {IC, 1}, {.beta = 1.0f, .offs = {dout_off, inp_off, w_off}});
}

void NanoChat::rmsnorm(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& rstd, uint32_t rstd_off,
                       const Buffer& inp, uint32_t inp_off, uint32_t N, uint32_t C, float gain) {
    nk("rmsnorm_forward").dispatch(enc, N * kSubgroup, {{"out", out}, {"outOff", out_off}, {"rstd", rstd},
                                                        {"rstdOff", rstd_off}, {"inp", inp}, {"inpOff", inp_off},
                                                        {"N", N}, {"C", C}, {"gain", gain}, {"eps", cfg_.eps}});
}

void NanoChat::rmsnorm_backward(Encoder& enc, const Buffer& dinp, uint32_t dinp_off, float beta, const Buffer& dout,
                                uint32_t dout_off, const Buffer& inp, uint32_t inp_off, const Buffer& rstd,
                                uint32_t rstd_off, uint32_t N, uint32_t C, float gain) {
    nk("rmsnorm_backward").dispatch(enc, N * kSubgroup,
                                    {{"dinp", dinp}, {"dinpOff", dinp_off}, {"beta", beta}, {"dout", dout},
                                     {"doutOff", dout_off}, {"inp", inp}, {"inpOff", inp_off}, {"rstd", rstd},
                                     {"rstdOff", rstd_off}, {"N", N}, {"C", C}, {"gain", gain}});
}

void NanoChat::attention_forward(Encoder& enc, uint32_t l) {
    uint32_t B = B_, T = T_, C = cfg_.C, NH = cfg_.NH, hd = cfg_.head_dim();
    uint32_t o1 = l * B * T * C, oa = l * B * NH * T * T;
    std::array<uint32_t, 2> qkv{T * C, hd}, att{NH * T * T, T * T};
    Batch heads_s{B * NH, NH, qkv, qkv, att}, heads_y{B * NH, NH, att, qkv, qkv};
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    // S = Qn Kn^T on and below the diagonal, P = softmax(scale S), Y = P V
    (*mm_nt)(enc, a["qn"], a["kn"], a["att"], T, T, hd, {C, 1}, {1, C},
             {.offs = {o1, o1, oa}, .ldc = T, .batch = heads_s, .causal = 1});
    gk("attention_softmax").dispatch(enc, B * NH * T * kSubgroup, {{"att", a["att"]}, {"attOff", oa},
                                                                   {"rows", B * NH * T}, {"T", T}, {"scale", scale}});
    (*mm_nn)(enc, a["att"], a["v"], a["y"], T, hd, T, {T, 1}, {C, 1},
             {.offs = {oa, o1, o1}, .ldc = C, .batch = heads_y, .causal = 2});
}

void NanoChat::attention_backward(Encoder& enc, uint32_t l) {
    uint32_t B = B_, T = T_, C = cfg_.C, NH = cfg_.NH, hd = cfg_.head_dim();
    uint32_t o1 = l * B * T * C, oa = l * B * NH * T * T;
    std::array<uint32_t, 2> qkv{T * C, hd}, att{NH * T * T, T * T};
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    // dP = dY V^T, then dS = scale P (dP - rowsum(P dP))
    (*mm_nt)(enc, d["y"], a["v"], d["att"], T, T, hd, {C, 1}, {1, C},
             {.offs = {0, o1, 0}, .ldc = T, .batch = {B * NH, NH, qkv, qkv, att}, .causal = 1});
    gk("attention_backward_softmax").dispatch(enc, B * NH * T * kSubgroup,
                                              {{"datt", d["att"]}, {"dattOff", 0}, {"att", a["att"]}, {"attOff", oa},
                                               {"rows", B * NH * T}, {"T", T}, {"scale", scale}});
    // dQn = dS Kn, dKn = dS^T Qn and dV = P^T dY
    (*mm_nn)(enc, d["att"], a["kn"], d["q"], T, hd, T, {T, 1}, {C, 1},
             {.offs = {0, o1, 0}, .ldc = C, .batch = {B * NH, NH, att, qkv, qkv}, .causal = 2});
    (*mm_tn)(enc, d["att"], a["qn"], d["k"], T, hd, T, {1, T}, {C, 1},
             {.offs = {0, o1, 0}, .ldc = C, .batch = {B * NH, NH, att, qkv, qkv}, .causal = 3});
    (*mm_tn)(enc, a["att"], d["y"], d["v"], T, hd, T, {1, T}, {C, 1},
             {.offs = {oa, 0, 0}, .ldc = C, .batch = {B * NH, NH, att, qkv, qkv}, .causal = 3});
}

void NanoChat::forward(Encoder& enc) {
    uint32_t C = cfg_.C, NH = cfg_.NH, hd = cfg_.head_dim(), BT = B_ * T_;
    nk("embed_forward").dispatch(enc, BT * C, {{"out", a["emb"]}, {"p", p}, {"tokens", tokens},
                                               {"wteOff", po("wte")}, {"BT", BT}, {"C", C}});
    rmsnorm(enc, a["res"], 0, a["rstd_e"], 0, a["emb"], 0, BT, C, 1.0f);
    for (uint32_t l = 0; l < cfg_.L; ++l) {
        uint32_t o1 = l * BT * C, o4 = l * BT * 4 * C, xoff = o1, wq = po("qkvw", l);
        rmsnorm(enc, a["h1"], o1, a["rstd1"], l * BT, a["res"], xoff, BT, C, 1.0f);
        linear(enc, a["q"], o1, a["h1"], o1, wq, BT, C, C);
        linear(enc, a["k"], o1, a["h1"], o1, wq + C * C, BT, C, C);
        linear(enc, a["v"], o1, a["h1"], o1, wq + 2 * C * C, BT, C, C);
        for (const char* qk : {"q", "k"}) {
            nk("rotary_forward").dispatch(enc, BT * C / 2, {{"x", a[qk]}, {"xOff", o1}, {"cs", rope_},
                                                            {"maxT", cfg_.maxT}, {"BT", BT}, {"T", T_}, {"C", C},
                                                            {"hd", hd}});
        }
        rmsnorm(enc, a["qn"], o1, a["rstd_q"], l * BT * NH, a["q"], o1, BT * NH, hd, cfg_.qk_gain);
        rmsnorm(enc, a["kn"], o1, a["rstd_k"], l * BT * NH, a["k"], o1, BT * NH, hd, cfg_.qk_gain);
        attention_forward(enc, l);
        linear(enc, a["proj"], 0, a["y"], o1, po("attprojw", l), BT, C, C);
        gk("residual_forward").dispatch(enc, BT * C, {{"out", a["res2"]}, {"outOff", o1}, {"a", a["res"]},
                                                      {"aOff", xoff}, {"b", a["proj"]}, {"bOff", 0}, {"n", BT * C}});
        rmsnorm(enc, a["h2"], o1, a["rstd2"], l * BT, a["res2"], o1, BT, C, 1.0f);
        linear(enc, a["f"], o4, a["h2"], o1, po("fcw", l), BT, C, 4 * C);
        nk("relu2_forward").dispatch(enc, BT * 4 * C, {{"out", a["r"]}, {"outOff", o4}, {"inp", a["f"]},
                                                       {"inpOff", o4}, {"n", BT * 4 * C}});
        linear(enc, a["proj"], 0, a["r"], o4, po("fcprojw", l), BT, 4 * C, C);
        gk("residual_forward").dispatch(enc, BT * C, {{"out", a["res"]}, {"outOff", (l + 1) * BT * C},
                                                      {"a", a["res2"]}, {"aOff", o1}, {"b", a["proj"]}, {"bOff", 0},
                                                      {"n", BT * C}});
    }
    rmsnorm(enc, a["xf"], 0, a["rstd_f"], 0, a["res"], cfg_.L * BT * C, BT, C, 1.0f);
    linear(enc, a["logits"], 0, a["xf"], 0, po("lm_head"), BT, C, cfg_.V);
    nk("softcap_crossentropy_forward").dispatch(enc, BT * kSubgroup,
                                                {{"probs", a["probs"]}, {"logits", a["logits"]},
                                                 {"losses", a["losses"]}, {"targets", targets}, {"BT", BT},
                                                 {"V", cfg_.V}, {"Vr", cfg_.vocab()}, {"cap", cfg_.softcap}});
}

void NanoChat::backward(Encoder& enc) {
    uint32_t C = cfg_.C, NH = cfg_.NH, hd = cfg_.head_dim(), BT = B_ * T_;
    gk("fill").dispatch(enc, static_cast<uint32_t>(layout_.total()),
                        {{"x", g}, {"off", 0}, {"n", layout_.total()}, {"value", 0.0f}});
    nk("softcap_crossentropy_backward").dispatch(enc, BT * cfg_.V,
                                                 {{"dlogits", d["logits"]}, {"probs", a["probs"]},
                                                  {"logits", a["logits"]}, {"targets", targets}, {"BT", BT},
                                                  {"V", cfg_.V}, {"Vr", cfg_.vocab()},
                                                  {"dloss", 1.0f / static_cast<float>(BT)}, {"cap", cfg_.softcap}});
    linear_backward(enc, d["xf"], 0.0f, d["logits"], 0, a["xf"], 0, po("lm_head"), BT, C, cfg_.V);
    rmsnorm_backward(enc, d["x"], 0, 0.0f, d["xf"], 0, a["res"], cfg_.L * BT * C, a["rstd_f"], 0, BT, C, 1.0f);
    for (uint32_t l = cfg_.L; l-- > 0;) {
        uint32_t o1 = l * BT * C, o4 = l * BT * 4 * C, xoff = o1, wq = po("qkvw", l);
        // MLP block, with d["x"] holding the gradient of the block output
        linear_backward(enc, d["r"], 0.0f, d["x"], 0, a["r"], o4, po("fcprojw", l), BT, 4 * C, C);
        nk("relu2_backward").dispatch(enc, BT * 4 * C, {{"dinp", d["r"]}, {"dinpOff", 0}, {"inp", a["f"]},
                                                        {"inpOff", o4}, {"dout", d["r"]}, {"doutOff", 0},
                                                        {"n", BT * 4 * C}});
        linear_backward(enc, d["h"], 0.0f, d["r"], 0, a["h2"], o1, po("fcw", l), BT, C, 4 * C);
        rmsnorm_backward(enc, d["x"], 0, 1.0f, d["h"], 0, a["res2"], o1, a["rstd2"], l * BT, BT, C, 1.0f);
        // attention block, with d["x"] now holding the gradient of res2
        linear_backward(enc, d["y"], 0.0f, d["x"], 0, a["y"], o1, po("attprojw", l), BT, C, C);
        attention_backward(enc, l);
        rmsnorm_backward(enc, d["q"], 0, 0.0f, d["q"], 0, a["q"], o1, a["rstd_q"], l * BT * NH, BT * NH, hd,
                         cfg_.qk_gain);
        rmsnorm_backward(enc, d["k"], 0, 0.0f, d["k"], 0, a["k"], o1, a["rstd_k"], l * BT * NH, BT * NH, hd,
                         cfg_.qk_gain);
        for (const char* qk : {"q", "k"}) {
            nk("rotary_backward").dispatch(enc, BT * C / 2, {{"dx", d[qk]}, {"dxOff", 0}, {"cs", rope_},
                                                             {"maxT", cfg_.maxT}, {"BT", BT}, {"T", T_}, {"C", C},
                                                             {"hd", hd}});
        }
        linear_backward(enc, d["h"], 0.0f, d["q"], 0, a["h1"], o1, wq, BT, C, C);
        linear_backward(enc, d["h"], 1.0f, d["k"], 0, a["h1"], o1, wq + C * C, BT, C, C);
        linear_backward(enc, d["h"], 1.0f, d["v"], 0, a["h1"], o1, wq + 2 * C * C, BT, C, C);
        rmsnorm_backward(enc, d["x"], 0, 1.0f, d["h"], 0, a["res"], xoff, a["rstd1"], l * BT, BT, C, 1.0f);
    }
    rmsnorm_backward(enc, d["emb"], 0, 0.0f, d["x"], 0, a["emb"], 0, a["rstd_e"], 0, BT, C, 1.0f);
    nk("embed_backward").dispatch(enc, BT * C, {{"g", g}, {"dout", d["emb"]}, {"tokens", tokens},
                                                {"wteOff", po("wte")}, {"BT", BT}, {"C", C}});
}

void NanoChat::adamw(Encoder& enc, double lr_scale) {
    int t = ++step_;
    double dmodel = std::pow(cfg_.C / 768.0, -0.5);
    struct Group {
        const char* name;
        double lr, beta1, beta2, wd;
    };
    const Group groups[] = {{"lm_head", 0.004 * dmodel, 0.8, 0.96, 0.01}, {"wte", 0.2 * dmodel, 0.8, 0.995, 0.001}};
    for (const auto& gr : groups) {
        const auto& e = layout_.at(gr.name);
        gk("adamw").dispatch(enc, static_cast<uint32_t>(e.size),
                             {{"p", p}, {"g", g}, {"m", m}, {"v", v}, {"off", e.offset}, {"n", e.size},
                              {"lr", gr.lr * lr_scale}, {"beta1", gr.beta1}, {"beta2", gr.beta2}, {"eps", 1e-10},
                              {"wd", gr.wd}, {"bc1", 1.0 - std::pow(gr.beta1, t)}, {"bc2", 1.0 - std::pow(gr.beta2, t)}});
    }
}

std::vector<MuonGroup> NanoChat::muon_groups() const {
    uint32_t L = cfg_.L, C = cfg_.C;
    return {{layout_.at("qkvw").offset, 3 * L, C, C},
            {layout_.at("attprojw").offset, L, C, C},
            {layout_.at("fcw").offset, L, 4 * C, C},
            {layout_.at("fcprojw").offset, L, C, 4 * C}};
}

float NanoChat::loss() {
    size_t BT = size_t{B_} * T_;
    std::vector<float> l = dev_.read(a["losses"], BT);
    double sum = 0.0;
    for (float x : l) sum += x;
    return static_cast<float>(sum / static_cast<double>(BT));
}

NanoChatState load_nanochat_state(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    int32_t h[256];
    float f[256];
    in.read(reinterpret_cast<char*>(h), sizeof(h));
    in.read(reinterpret_cast<char*>(f), sizeof(f));
    if (!in || h[0] != 20261219 || h[1] != 1) throw std::runtime_error(path + " is not a nanochat reference state");
    NanoChatState s;
    s.cfg.V = static_cast<uint32_t>(h[2]);
    s.cfg.Vreal = static_cast<uint32_t>(h[3]);
    s.cfg.maxT = static_cast<uint32_t>(h[4]);
    s.cfg.L = static_cast<uint32_t>(h[5]);
    s.cfg.NH = static_cast<uint32_t>(h[6]);
    s.cfg.C = static_cast<uint32_t>(h[7]);
    s.B = static_cast<uint32_t>(h[8]);
    s.T = static_cast<uint32_t>(h[9]);
    size_t n = static_cast<size_t>(h[10]), steps = static_cast<size_t>(h[11]), BT = size_t{s.B} * s.T;
    s.cfg.softcap = f[0];
    s.cfg.qk_gain = f[1];
    s.cfg.eps = f[2];
    s.cfg.rope_base = f[3];
    s.muon.lr = f[4];
    s.muon.momentum = f[5];
    s.muon.beta2 = f[6];
    s.muon.wd = f[7];
    auto read = [&](auto& vec, size_t count) {
        vec.resize(count);
        in.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(count * 4));
    };
    read(s.params, n);
    read(s.x, BT);
    read(s.y, BT);
    read(s.logits, BT * s.cfg.vocab());
    std::vector<float> loss;
    read(loss, 1);
    s.loss = loss[0];
    read(s.grads, n);
    read(s.step_losses, steps);
    if (!in) throw std::runtime_error(path + " ended early");
    return s;
}

}  // namespace hne::shaders
