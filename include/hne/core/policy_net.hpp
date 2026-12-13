#pragma once

#include "normalizer.hpp"
#include "types.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace hne {

// A trained MLP actor evaluated in plain C++, from the JSON that
// Trainer::export_policy_json writes. It needs no LibTorch, which makes it fit
// for a game's runtime on each platform (the web and phones included): the
// observation is normalised as in training, then the layers run as
// matrix-vector products with the policy's activation between them.
class PolicyNet {
public:
    PolicyNet() = default;

    static PolicyNet from_json(const nlohmann::json& j);
    // Reads the file at `path`; throws std::runtime_error when it can't.
    static PolicyNet load(const std::string& path);

    [[nodiscard]] int32_t obs_size() const { return obs_size_; }
    [[nodiscard]] int32_t act_size() const { return act_size_; }
    [[nodiscard]] const SpaceSpec& observation_space() const { return obs_space_; }
    [[nodiscard]] const SpaceSpec& action_space() const { return act_space_; }

    // The network's output for one observation: the action's mean for a
    // continuous space, the logits for a discrete one. `out` holds act_size().
    void forward(std::span<const float> observation, std::span<float> out) const;

    // The deterministic action: the mean, or the logit that is largest.
    [[nodiscard]] Action act(const Tensor& observation) const;

private:
    struct Layer {
        int32_t in = 0;
        int32_t out = 0;
        std::vector<float> weight;  // out rows of in values
        std::vector<float> bias;
    };

    SpaceSpec obs_space_;
    SpaceSpec act_space_;
    int32_t obs_size_ = 0;
    int32_t act_size_ = 0;
    Activation activation_ = Activation::Tanh;
    bool normalize_ = false;
    RunningMeanStd obs_norm_;
    float clip_observations_ = 10.0f;
    std::vector<Layer> layers_;
    int32_t widest_ = 0;
};

} // namespace hne
