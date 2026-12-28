#ifdef HNE_TRAINING

#include <hne/training/checkpoint.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>

namespace hne::checkpoint {

bool save(const std::string& path,
          const IPolicy& policy,
          const torch::optim::Adam& optimizer,
          const CheckpointData& data) {
    try {
        // Save as a bundle: policy state dict + optimizer state dict + metadata
        torch::serialize::OutputArchive archive;

        // Policy parameters
        auto policy_params = policy.named_parameters();
        for (const auto& p : policy_params) {
            archive.write(std::string("policy.") + p.key(), p.value());
        }

        // Metadata as tensors
        archive.write("meta.iteration",
            torch::tensor(static_cast<int64_t>(data.iteration)));
        archive.write("meta.total_timesteps",
            torch::tensor(data.total_timesteps));

        // Config as JSON string stored in a tensor
        nlohmann::json config_json;
        to_json(config_json, data.config);
        std::string config_str = config_json.dump();
        auto config_tensor = torch::zeros({static_cast<int64_t>(config_str.size())},
                                           torch::kByte);
        std::memcpy(config_tensor.data_ptr(), config_str.data(), config_str.size());
        archive.write("meta.config", config_tensor);

        std::string norm_str = data.normalizers.dump();
        auto norm_tensor = torch::zeros({static_cast<int64_t>(norm_str.size())}, torch::kByte);
        std::memcpy(norm_tensor.data_ptr(), norm_str.data(), norm_str.size());
        archive.write("meta.normalizers", norm_tensor);

        // Adam's moments and step counts.
        torch::serialize::OutputArchive optimizer_archive;
        optimizer.save(optimizer_archive);
        archive.write("optimizer", optimizer_archive);

        // Renamed once it is whole, so a stop halfway keeps the file before it.
        const std::string partial = path + ".partial";
        archive.save_to(partial);
        std::filesystem::rename(partial, path);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[HNE] Checkpoint save error: " << e.what() << std::endl;
        return false;
    }
}

bool load(const std::string& path,
          IPolicy& policy,
          torch::optim::Adam& optimizer,
          CheckpointData& data) {
    try {
        torch::serialize::InputArchive archive;
        archive.load_from(path);

        // Load policy parameters
        auto policy_params = policy.named_parameters();
        for (auto& p : policy_params) {
            torch::Tensor loaded;
            archive.read(std::string("policy.") + p.key(), loaded);
            p.value().data().copy_(loaded);
        }

        // Load metadata
        torch::Tensor iter_t, ts_t, config_t;
        archive.read("meta.iteration", iter_t);
        archive.read("meta.total_timesteps", ts_t);
        data.iteration = static_cast<int32_t>(iter_t.item<int64_t>());
        data.total_timesteps = ts_t.item<int64_t>();

        archive.read("meta.config", config_t);
        std::string config_str(static_cast<char*>(config_t.data_ptr()),
                                config_t.numel());
        auto config_json = nlohmann::json::parse(config_str);
        from_json(config_json, data.config);

        // Checkpoints from before normalisation have none.
        torch::Tensor norm_t;
        if (archive.try_read("meta.normalizers", norm_t)) {
            std::string norm_str(static_cast<char*>(norm_t.data_ptr()), norm_t.numel());
            data.normalizers = nlohmann::json::parse(norm_str);
        }

        // Older checkpoints have no optimizer, which then starts afresh.
        torch::serialize::InputArchive optimizer_archive;
        if (archive.try_read("optimizer", optimizer_archive)) {
            optimizer.load(optimizer_archive);
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "[HNE] Checkpoint load error: " << e.what() << std::endl;
        return false;
    }
}

bool export_policy(const std::string& path,
                   IPolicy& policy,
                   const SpaceSpec& obs_space,
                   const SpaceSpec& act_space,
                   int32_t obs_size,
                   const nlohmann::json& extra_meta) {
    try {
        policy.eval();
        torch::serialize::OutputArchive archive;

        // Persist the parameters needed for native inference loading.
        for (const auto& p : policy.named_parameters()) {
            const auto& name = p.key();
            if (name.rfind("shared.", 0) == 0 ||
                name.rfind("actor_head.", 0) == 0 ||
                name == "log_std") {
                archive.write(std::string("policy.") + name, p.value());
            }
        }

        // Store model and space metadata as JSON in a byte tensor.
        nlohmann::json meta;
        to_json(meta["obs_space"], obs_space);
        to_json(meta["act_space"], act_space);
        meta["obs_size"] = obs_size;
        meta["format"] = "hne_native_policy_v1";
        for (const auto& [key, value] : extra_meta.items()) meta[key] = value;

        std::map<int32_t, int32_t> hidden_sizes;
        for (const auto& p : policy.named_parameters()) {
            const auto& name = p.key();
            if (name.rfind("shared.", 0) != 0 || !name.ends_with(".weight")) {
                continue;
            }

            const auto index_end = name.find('.', 7);
            if (index_end == std::string::npos) {
                continue;
            }

            const auto index_str = name.substr(7, index_end - 7);
            hidden_sizes.emplace(std::stoi(index_str),
                                 static_cast<int32_t>(p.value().size(0)));
        }

        meta["hidden_sizes"] = nlohmann::json::array();
        for (const auto& [_, size] : hidden_sizes) {
            meta["hidden_sizes"].push_back(size);
        }

        std::string meta_str = meta.dump();
        auto meta_tensor = torch::zeros({static_cast<int64_t>(meta_str.size())},
                                        torch::kByte);
        std::memcpy(meta_tensor.data_ptr(), meta_str.data(), meta_str.size());
        archive.write("meta.json", meta_tensor);

        archive.save_to(path);

        policy.train();
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[HNE] Policy export error: " << e.what() << std::endl;
        return false;
    }
}

namespace {

nlohmann::json layer_json(const torch::Tensor& weight, const torch::Tensor& bias) {
    auto w = weight.detach().to(torch::kFloat32).contiguous();
    auto b = bias.detach().to(torch::kFloat32).contiguous();
    const float* wp = w.data_ptr<float>();
    const float* bp = b.data_ptr<float>();
    return {
        {"in", w.size(1)},
        {"out", w.size(0)},
        {"weight", std::vector<float>(wp, wp + w.numel())},
        {"bias", std::vector<float>(bp, bp + b.numel())},
    };
}

} // namespace

bool export_policy_json(const std::string& path,
                        IPolicy& policy,
                        const SpaceSpec& obs_space,
                        const SpaceSpec& act_space,
                        int32_t obs_size,
                        const nlohmann::json& extra_meta) {
    try {
        std::map<std::string, torch::Tensor> params;
        for (const auto& p : policy.named_parameters()) params[p.key()] = p.value();

        // The actor's trunk is "shared.<i>.weight" for the Linear at index i of
        // the Sequential (activations sit between them), then "actor_head".
        std::map<int32_t, std::string> trunk;
        for (const auto& [name, _] : params) {
            if (name.rfind("shared.", 0) != 0 || !name.ends_with(".weight")) continue;
            trunk.emplace(std::stoi(name.substr(7, name.find('.', 7) - 7)),
                          name.substr(0, name.size() - 7));
        }
        if (!params.contains("actor_head.weight")) {
            throw std::runtime_error("policy has no actor_head");
        }

        nlohmann::json j;
        j["format"] = "hne_policy_json_v1";
        to_json(j["obs_space"], obs_space);
        to_json(j["act_space"], act_space);
        j["obs_size"] = obs_size;
        j["activation"] = "tanh";
        for (const auto& [key, value] : extra_meta.items()) j[key] = value;
        j["layers"] = nlohmann::json::array();
        for (const auto& [_, prefix] : trunk) {
            j["layers"].push_back(layer_json(params.at(prefix + ".weight"), params.at(prefix + ".bias")));
        }
        j["layers"].push_back(layer_json(params.at("actor_head.weight"), params.at("actor_head.bias")));

        std::ofstream f(path);
        f << j.dump();
        return static_cast<bool>(f);
    } catch (const std::exception& e) {
        std::cerr << "[HNE] Policy JSON export error: " << e.what() << std::endl;
        return false;
    }
}

} // namespace hne::checkpoint

#endif // HNE_TRAINING
