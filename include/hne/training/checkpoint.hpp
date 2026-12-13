#pragma once

#ifdef HNE_TRAINING

#include "../core/policy.hpp"
#include "trainer_config.hpp"
#include <string>
#include <torch/torch.h>

namespace hne {

struct CheckpointData {
    int32_t iteration = 0;
    int64_t total_timesteps = 0;
    TrainerConfig config;
    // Running statistics the trainer normalises with ({"obs": ..., "ret": ...}).
    nlohmann::json normalizers = nlohmann::json::object();
};

namespace checkpoint {

bool save(const std::string& path,
          const IPolicy& policy,
          const torch::optim::Adam& optimizer,
          const CheckpointData& data);

bool load(const std::string& path,
          IPolicy& policy,
          torch::optim::Adam& optimizer,
          CheckpointData& data);

// `extra_meta` is merged into the export's metadata: "activation" and, for a
// policy trained on normalised observations, "obs_norm" and "clip_observations".
bool export_policy(const std::string& path,
                   IPolicy& policy,
                   const SpaceSpec& obs_space,
                   const SpaceSpec& act_space,
                   int32_t obs_size,
                   const nlohmann::json& extra_meta = nlohmann::json::object());

// The actor of an MLPPolicy as JSON for hne::PolicyNet (format
// "hne_policy_json_v1"): the spaces, the activation, the observation
// statistics if any, and each layer's weights row by row.
bool export_policy_json(const std::string& path,
                        IPolicy& policy,
                        const SpaceSpec& obs_space,
                        const SpaceSpec& act_space,
                        int32_t obs_size,
                        const nlohmann::json& extra_meta = nlohmann::json::object());

} // namespace checkpoint

} // namespace hne

#endif // HNE_TRAINING
