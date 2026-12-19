#pragma once

#include <hne/shaders/device.hpp>
#include <hne/shaders/matmul.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hne::shaders {

// The GPT-2 of llm.c: LayerNorm, tanh GELU, learned positions and a token embedding tied to the output head, in
// fp32. V can be padded above the vocabulary that the softmax normalizes over (Vreal), as llm.c pads 50257 to 50304.
struct GPT2Config {
    uint32_t V = 256;     // vocabulary, padded
    uint32_t maxT = 64;   // context length
    uint32_t L = 2;       // layers
    uint32_t NH = 4;      // heads
    uint32_t C = 128;     // width
    uint32_t Vreal = 0;   // vocabulary of the softmax, 0 for V
    [[nodiscard]] uint32_t vocab() const { return Vreal ? Vreal : V; }
};

// Names, shapes and offsets of the parameters in one flat buffer, in llm.c order, which lets llm.c checkpoints load
// as they are.
class ParamLayout {
public:
    struct Entry {
        std::string name;
        size_t offset;
        std::vector<size_t> shape;
        size_t size;
    };
    ParamLayout() = default;
    explicit ParamLayout(const std::vector<std::pair<std::string, std::vector<size_t>>>& shapes);
    [[nodiscard]] const std::vector<Entry>& entries() const { return entries_; }
    [[nodiscard]] const Entry& at(std::string_view name) const;
    // The offset of `name`, or of its matrix for `layer` when the parameter is a stack over layers.
    [[nodiscard]] size_t offset(std::string_view name, uint32_t layer = 0) const;
    [[nodiscard]] size_t total() const { return total_; }

private:
    std::vector<Entry> entries_;
    size_t total_ = 0;
};

ParamLayout gpt2_layout(const GPT2Config& cfg);
// Ones for the LayerNorm weights, zeros for the biases, and N(0, 0.02) for the rest, with the projections into the
// residual stream scaled by 1 / sqrt(2 L) as in GPT-2. The numbers are the same on all platforms for a seed.
std::vector<float> gpt2_init(const GPT2Config& cfg, uint64_t seed = 0);

// Hyperparameters are doubles, as in Python, and the bias corrections are computed in double before they become fp32
// kernel arguments, which keeps the updates bit-identical to the SlangPy implementation.
struct AdamWParams {
    double lr = 1e-3;
    double beta1 = 0.9;
    double beta2 = 0.95;
    double eps = 1e-8;
    double wd = 0.1;
};

// (offset, count) ranges of the parameter buffer.
using Ranges = std::vector<std::pair<size_t, size_t>>;

// GPT-2 training state on the GPU, with the parameters, gradients, Adam moments and activations in buffers and each
// pass encoded as a sequence of kernel dispatches. The embedding and the loss are virtual, which lets models with
// other inputs and outputs (patches of frames, pixels) reuse the transformer blocks, the backward pass and AdamW.
class GPT2 {
public:
    GPT2(Device& dev, const GPT2Config& cfg, uint32_t B, uint32_t T, std::span<const float> params,
         MatMulKind mm = MatMulKind::Tiled);
    // A model that shares the parameter buffer of another, as a batch-1 sampler or a planner does.
    GPT2(Device& dev, const GPT2Config& cfg, uint32_t B, uint32_t T, const Buffer& shared_params,
         MatMulKind mm = MatMulKind::Tiled);
    virtual ~GPT2() = default;
    GPT2(const GPT2&) = delete;
    GPT2& operator=(const GPT2&) = delete;

    // Uploads B x T tokens and targets.
    void set_batch(std::span<const int32_t> tokens, std::span<const int32_t> targets);

    // The forward pass with the loss, then the backward pass, which zeroes the gradients and accumulates into them.
    void forward(Encoder& enc);
    void backward(Encoder& enc);
    virtual void embed_forward(Encoder& enc);
    void blocks_forward(Encoder& enc);
    void head_forward(Encoder& enc);
    virtual void loss_forward(Encoder& enc);
    virtual void loss_backward(Encoder& enc);
    void head_backward(Encoder& enc);
    void blocks_backward(Encoder& enc);
    virtual void embed_backward(Encoder& enc);

    // AdamW over the whole buffer or over ranges of it, and AdamW with one second moment per segment of S
    // parameters (the subgroup level of the hierarchical optimizer, in the spirit of Adam-mini).
    void adamw(Encoder& enc, const AdamWParams& hp, const Ranges& ranges = {});
    void adamw_seg(Encoder& enc, const AdamWParams& hp, const Ranges& ranges = {}, uint32_t S = 32);
    // Forward, backward and AdamW in one submission.
    void train_step(const AdamWParams& hp);
    // The mean loss of the last forward pass, after waiting for it.
    float loss();

    [[nodiscard]] Device& device() const { return dev_; }
    [[nodiscard]] const GPT2Config& config() const { return cfg_; }
    [[nodiscard]] uint32_t batch() const { return B_; }
    [[nodiscard]] uint32_t seq() const { return T_; }
    [[nodiscard]] size_t n_params() const { return layout_.total(); }
    [[nodiscard]] const ParamLayout& layout() const { return layout_; }
    [[nodiscard]] uint32_t po(std::string_view name, uint32_t layer = 0) const {
        return static_cast<uint32_t>(layout_.offset(name, layer));
    }
    [[nodiscard]] int step_count() const { return step_; }

    // A kernel of gpt2.slang, and a fill of n values from off with value.
    const Kernel& kernel(const std::string& name);
    void fill(Encoder& enc, const Buffer& buf, uint32_t off, uint32_t n, float value);

    // y[N, OC] = x[N, IC] W^T + b for the matrix W (OC x IC) at po(w, layer), and the gradients of that product.
    void linear(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& inp, uint32_t inp_off,
                std::string_view w, std::string_view b, uint32_t N, uint32_t IC, uint32_t OC, uint32_t layer = 0);
    void linear_backward(Encoder& enc, const Buffer& dinp, const Buffer& dout, uint32_t dout_off, const Buffer& inp,
                         uint32_t inp_off, std::string_view w, std::string_view b, uint32_t N, uint32_t IC,
                         uint32_t OC, uint32_t layer = 0);

    Buffer p, g, m, v;          // parameters, gradients and Adam moments
    Buffer tokens, targets;     // B x T int32
    std::map<std::string, Buffer> a;  // activations, with all layers stacked in one buffer per kind
    std::map<std::string, Buffer> d;  // gradient scratch, reused across layers
    std::unique_ptr<MatMul> mm_nt, mm_nn, mm_tn;

protected:
    void layernorm(Encoder& enc, const Buffer& out, uint32_t out_off, const Buffer& mean, const Buffer& rstd,
                   uint32_t stat_off, const Buffer& inp, uint32_t inp_off, std::string_view w, std::string_view b,
                   uint32_t layer = 0);
    void layernorm_backward(Encoder& enc, const Buffer& dinp, float beta, const Buffer& dout, const Buffer& inp,
                            uint32_t inp_off, const Buffer& mean, const Buffer& rstd, uint32_t stat_off,
                            std::string_view w, std::string_view b, uint32_t layer = 0);
    void colsum(Encoder& enc, const Buffer& part, uint32_t off, uint32_t C);
    void attention_forward(Encoder& enc, uint32_t l);
    void attention_backward(Encoder& enc, uint32_t l);
    [[nodiscard]] Batch heads(std::array<uint32_t, 2> a, std::array<uint32_t, 2> b, std::array<uint32_t, 2> c) const;

    Device& dev_;
    GPT2Config cfg_;
    uint32_t B_, T_;
    ParamLayout layout_;
    uint32_t P_;  // partial sums of the column sums, one per CHUNK rows
    int step_ = 0;
    Buffer vs_;   // the segment moments of adamw_seg
    std::map<std::string, Kernel> k_;

private:
    void init(MatMulKind mm);
};

// The (offset, L, r, c) stacks of block matrices that Muon updates, and the ranges that stay with AdamW. The fused
// qkv weight of a layer is three C x C matrices in consecutive rows, which Muon treats separately, as nanochat does
// with its separate q, k and v projections.
struct MuonGroup {
    size_t offset;
    uint32_t L, r, c;
};
std::pair<std::vector<MuonGroup>, Ranges> gpt2_muon_groups(const GPT2& model);

// llm.c files: fp32 checkpoints of version 3 and the debug state of its GPT-2 124M test.
struct LlmcCheckpoint {
    GPT2Config cfg;
    std::vector<float> params;
};
LlmcCheckpoint load_llmc_checkpoint(const std::string& path);

struct LlmcDebugState {
    uint32_t B = 0, T = 0;
    std::vector<int32_t> x, y;
    std::vector<float> logits;  // B T x Vreal
    float loss = 0.0f;
    std::vector<float> grads;
};
LlmcDebugState load_llmc_debug_state(const std::string& path, const GPT2Config& cfg, size_t n_params);

}  // namespace hne::shaders
