#pragma once

#include <hne/shaders/device.hpp>
#include <hne/shaders/gpt2.hpp>
#include <hne/shaders/matmul.hpp>
#include <hne/shaders/muon.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hne::shaders {

// The transformer of nanochat (karpathy/nanochat, nanochat/gpt.py at commit 92d63d4) in fp32: RMSNorm without
// parameters after the token embedding and before each block and the head, rotary embeddings with base 100000 in
// place of learned positions, QK norm with gain 1.2, a ReLU^2 MLP, linear layers without biases, an lm_head untied
// from the embedding, and logits softcapped at 15. RMSNorm uses the epsilon that F.rms_norm takes for fp32 tensors.
// The value embeddings, the smear gate, the residual and x0 lambdas, the backout term and the sliding-window layers
// of that commit are left out, since the kernels do not cover them yet, and attention spans the full context.
struct NanoChatConfig {
    uint32_t V = 256;    // vocabulary, padded
    uint32_t maxT = 64;  // context length
    uint32_t L = 2;      // layers
    uint32_t NH = 2;     // heads, of size C / NH
    uint32_t C = 128;    // width
    uint32_t Vreal = 0;  // vocabulary of the softmax, 0 for V
    float softcap = 15.0f;
    float qk_gain = 1.2f;
    float eps = 1.1920929e-07f;  // torch.finfo(torch.float32).eps, the default of F.rms_norm on fp32
    double rope_base = 100000.0;
    [[nodiscard]] uint32_t vocab() const { return Vreal ? Vreal : V; }
    [[nodiscard]] uint32_t head_dim() const { return C / NH; }
};

ParamLayout nanochat_layout(const NanoChatConfig& cfg);
// nanochat's init_weights: wte from N(0, 0.8), lm_head from N(0, 0.001), c_q, c_k and c_v uniform with the standard
// deviation 1 / sqrt(C), c_fc with 0.4 of it, and both projections into the residual stream at zero.
std::vector<float> nanochat_init(const NanoChatConfig& cfg, uint64_t seed = 0);

class NanoChat {
public:
    NanoChat(Device& dev, const NanoChatConfig& cfg, uint32_t B, uint32_t T, std::span<const float> params,
             MatMulKind mm = MatMulKind::Tiled);
    NanoChat(Device& dev, const NanoChatConfig& cfg, uint32_t B, uint32_t T, const Buffer& shared_params,
             MatMulKind mm = MatMulKind::Tiled);
    NanoChat(const NanoChat&) = delete;
    NanoChat& operator=(const NanoChat&) = delete;

    void set_batch(std::span<const int32_t> tokens, std::span<const int32_t> targets);
    void forward(Encoder& enc);
    void backward(Encoder& enc);

    // nanochat's AdamW groups, for the embedding (lr 0.2, betas 0.8 and 0.995, weight decay 0.001) and the lm_head
    // (lr 0.004, betas 0.8 and 0.96, weight decay 0.01), with eps 1e-10 and the rates scaled by 1 / sqrt(C / 768),
    // all multiplied by lr_scale.
    void adamw(Encoder& enc, double lr_scale = 1.0);
    // The block matrices for Muon, as nanochat groups them by shape. The q, k and v weights of a layer sit in
    // consecutive rows and count as three C x C matrices.
    [[nodiscard]] std::vector<MuonGroup> muon_groups() const;
    float loss();

    [[nodiscard]] Device& device() const { return dev_; }
    [[nodiscard]] const NanoChatConfig& config() const { return cfg_; }
    [[nodiscard]] const ParamLayout& layout() const { return layout_; }
    [[nodiscard]] size_t n_params() const { return layout_.total(); }
    [[nodiscard]] uint32_t po(std::string_view name, uint32_t layer = 0) const {
        return static_cast<uint32_t>(layout_.offset(name, layer));
    }

    Buffer p, g, m, v, tokens, targets;
    std::map<std::string, Buffer> a, d;
    std::unique_ptr<MatMul> mm_nt, mm_nn, mm_tn;

private:
    void init(MatMulKind mm);
    void linear(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& inp, uint32_t inp_off, uint32_t w_off,
                uint32_t N, uint32_t IC, uint32_t OC);
    void linear_backward(Encoder& enc, const Buffer& dinp, float beta, const Buffer& dout, uint32_t dout_off,
                         const Buffer& inp, uint32_t inp_off, uint32_t w_off, uint32_t N, uint32_t IC, uint32_t OC);
    void rmsnorm(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& rstd, uint32_t rstd_off,
                 const Buffer& inp, uint32_t inp_off, uint32_t N, uint32_t C, float gain);
    void rmsnorm_backward(Encoder& enc, const Buffer& dinp, uint32_t dinp_off, float beta, const Buffer& dout,
                          uint32_t dout_off, const Buffer& inp, uint32_t inp_off, const Buffer& rstd,
                          uint32_t rstd_off, uint32_t N, uint32_t C, float gain);
    void attention_forward(Encoder& enc, uint32_t l);
    void attention_backward(Encoder& enc, uint32_t l);
    const Kernel& gk(const std::string& name);
    const Kernel& nk(const std::string& name);

    Device& dev_;
    NanoChatConfig cfg_;
    uint32_t B_, T_;
    ParamLayout layout_;
    int step_ = 0;
    Buffer rope_;  // cosines, then sines, each maxT x head_dim / 2
    std::map<std::string, Kernel> k_;
};

// A reference state written by examples/nanochat/reference.py, which holds the config, the parameters, one batch, and
// the softcapped logits, loss and gradients of PyTorch in float64, followed by the losses of a few steps of nanochat's
// optimizer on the same batch, AdamW for the embedding and the lm_head and Muon for the block matrices.
struct NanoChatState {
    NanoChatConfig cfg;
    uint32_t B = 0, T = 0;
    std::vector<float> params;
    std::vector<int32_t> x, y;
    std::vector<float> logits;  // B T x Vreal
    float loss = 0.0f;
    std::vector<float> grads;
    MuonParams muon;
    std::vector<float> step_losses;
};
NanoChatState load_nanochat_state(const std::string& path);

}  // namespace hne::shaders
