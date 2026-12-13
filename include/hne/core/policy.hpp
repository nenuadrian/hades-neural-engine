#pragma once

#ifdef HNE_TRAINING

#include "types.hpp"
#include <torch/torch.h>
#include <vector>

namespace hne {

struct PolicyOutput {
    torch::Tensor action_logits;  // Discrete: [batch, n] | Continuous: mean [batch, dim]
    torch::Tensor value;          // [batch, 1]
    torch::Tensor log_std;        // Continuous only: [batch, dim] (unused for discrete)
};

class IPolicy : public torch::nn::Module {
public:
    ~IPolicy() override = default;
    virtual PolicyOutput forward(torch::Tensor observation) = 0;
};

// Default MLP actor-critic. The trunk registered as "shared" feeds the actor,
// and the critic too unless shared_trunk is false, when the critic gets a
// trunk of its own ("critic_trunk") of the same sizes. Continuous control
// usually trains better with the two apart.
class MLPPolicy : public IPolicy {
public:
    struct Config {
        int32_t obs_size = 0;
        SpaceSpec action_space;
        std::vector<int32_t> hidden_sizes = {64, 64};
        float init_log_std = 0.0f;
        bool shared_trunk = true;
        Activation activation = Activation::Tanh;
    };

    explicit MLPPolicy(const Config& config);

    PolicyOutput forward(torch::Tensor observation) override;

    [[nodiscard]] Activation activation() const { return activation_; }

private:
    torch::nn::Sequential shared_{nullptr};
    torch::nn::Sequential critic_trunk_{nullptr};
    torch::nn::Linear actor_head_{nullptr};
    torch::nn::Linear critic_head_{nullptr};
    torch::Tensor log_std_;
    SpaceSpec action_space_;
    bool continuous_ = false;
    Activation activation_ = Activation::Tanh;
};

} // namespace hne

#endif // HNE_TRAINING
