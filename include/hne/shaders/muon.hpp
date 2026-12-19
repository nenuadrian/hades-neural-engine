#pragma once

#include <hne/shaders/device.hpp>
#include <hne/shaders/gpt2.hpp>
#include <hne/shaders/matmul.hpp>

#include <optional>
#include <vector>

namespace hne::shaders {

// Settings of Muon. The defaults give the step of muon_step_fused in nanochat/optim.py (karpathy/nanochat at commit
// 92d63d4) in fp32, with Nesterov momentum, MuonEq row equilibration, five Polar Express iterations, Muon+
// renormalization to sqrt(min(r, c)), NorMuon variance reduction along the larger dimension, and a cautious
// weight-decay update with the learning rate scaled by sqrt(max(1, r / c)).
//
// tile, period, seg and tile_scale place parts of the step on the levels of the GPU, which makes the default Muon one
// point of a hierarchical optimizer. Momentum and the update stay per element, and MuonEq, the Muon+ renormalization
// and the NorMuon balance stay per matrix.
//   seg     NorMuon keeps one second moment per segment of seg consecutive values in a row, which one subgroup
//           reduces, in place of one per row or column (the subgroup level).
//   tile    Polar Express runs separately on the tile x tile blocks of a matrix, after normalizing the block,
//           blocks that a workgroup can hold in its own memory (the workgroup level).
//   period  the steps whose index is a multiple of period run Polar Express on whole matrices, and 0 keeps all
//           steps on tiles (how often the device level shares information across tiles).
//   spectral_tile_scale  scales each assembled tiled update to unit spectral norm, the norm of the polar factor of
//           Muon, from power_iters steps of a power iteration that starts from the vector of the step before, in
//           place of the Muon+ renormalization of whole matrices. Tiles that point the same way add up, which gives
//           a tiled update 1.5 to 2.8 times the spectral norm of Muon on a 30M model, and this setting corrects it.
struct MuonParams {
    double lr = 0.02;
    double momentum = 0.95;
    double beta2 = 0.9;
    double wd = 0.0;
    int ns_steps = 5;
    std::optional<uint32_t> tile;
    uint32_t period = 1;
    std::optional<uint32_t> seg;
    bool spectral_tile_scale = false;
    int power_iters = 3;
};

// Muon over stacks of L matrices of r x c in a flat parameter buffer, whose matrix products go through the products
// of a model, as nanochat stacks the matrices of its layers.
class Muon {
public:
    Muon(Device& dev, const Buffer& params, const Buffer& grads, MatMul& nt, MatMul& nn, MatMul& tn,
         std::vector<MuonGroup> groups, MuonParams hp = {});
    Muon(GPT2& model, std::vector<MuonGroup> groups, MuonParams hp = {});

    // One step for all groups, with the learning rate multiplied by lr_scale.
    void step(Encoder& enc, double lr_scale = 1.0);
    MuonParams& params() { return hp_; }

private:
    const Buffer& polar_full(Encoder& enc, uint32_t L, uint32_t r, uint32_t c);
    const Buffer& polar_tiles(Encoder& enc, uint32_t L, uint32_t r, uint32_t c);
    [[nodiscard]] uint32_t stats(uint32_t r, uint32_t c) const;
    const Kernel& k(const char* name);

    Device& dev_;
    Buffer p_, g_;
    MatMul &nt_, &nn_, &tn_;
    std::vector<MuonGroup> groups_;
    MuonParams hp_;
    uint32_t t_ = 0;
    std::vector<Buffer> m_, v_, pv_;
    Buffer x_, y_, A_, A2_, P_, rowss_, colss_, scale_, tiless_, py_, pz_, spec_;
    std::map<std::string, Kernel> kernels_;
};

}  // namespace hne::shaders
