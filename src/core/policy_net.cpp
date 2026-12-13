#include <hne/core/policy_net.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace hne {

PolicyNet PolicyNet::from_json(const nlohmann::json& j) {
    if (j.value("format", std::string()) != "hne_policy_json_v1") {
        throw std::runtime_error("PolicyNet: not an hne_policy_json_v1 export");
    }
    PolicyNet net;
    hne::from_json(j.at("obs_space"), net.obs_space_);
    hne::from_json(j.at("act_space"), net.act_space_);
    net.obs_size_ = j.at("obs_size").get<int32_t>();
    net.activation_ = activation_from_string(j.value("activation", std::string("tanh")));
    net.normalize_ = j.contains("obs_norm");
    if (net.normalize_) {
        j.at("obs_norm").get_to(net.obs_norm_);
        net.clip_observations_ = j.value("clip_observations", 10.0f);
        if (net.obs_norm_.size() != net.obs_size_) {
            throw std::runtime_error("PolicyNet: obs_norm size differs from obs_size");
        }
    }

    int32_t in = net.obs_size_;
    for (const auto& lj : j.at("layers")) {
        Layer layer;
        layer.in = lj.at("in").get<int32_t>();
        layer.out = lj.at("out").get<int32_t>();
        lj.at("weight").get_to(layer.weight);
        lj.at("bias").get_to(layer.bias);
        if (layer.in != in ||
            layer.weight.size() != static_cast<size_t>(layer.in) * layer.out ||
            layer.bias.size() != static_cast<size_t>(layer.out)) {
            throw std::runtime_error("PolicyNet: a layer's sizes don't chain");
        }
        in = layer.out;
        net.widest_ = std::max(net.widest_, layer.out);
        net.layers_.push_back(std::move(layer));
    }
    if (net.layers_.empty()) throw std::runtime_error("PolicyNet: no layers");
    net.act_size_ = in;
    return net;
}

PolicyNet PolicyNet::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("PolicyNet: can't open " + path);
    return from_json(nlohmann::json::parse(f));
}

void PolicyNet::forward(std::span<const float> observation, std::span<float> out) const {
    if (observation.size() != static_cast<size_t>(obs_size_) ||
        out.size() != static_cast<size_t>(act_size_)) {
        throw std::invalid_argument("PolicyNet::forward: wrong sizes");
    }
    std::vector<float> a(std::max(widest_, obs_size_)), b(std::max(widest_, obs_size_));
    std::copy(observation.begin(), observation.end(), a.begin());
    if (normalize_) obs_norm_.normalize(std::span<float>(a.data(), obs_size_), clip_observations_);

    for (size_t l = 0; l < layers_.size(); l++) {
        const Layer& layer = layers_[l];
        const bool last = l + 1 == layers_.size();
        for (int32_t o = 0; o < layer.out; o++) {
            const float* w = layer.weight.data() + static_cast<size_t>(o) * layer.in;
            float sum = layer.bias[o];
            for (int32_t i = 0; i < layer.in; i++) sum += w[i] * a[i];
            if (!last) {
                switch (activation_) {
                    case Activation::Tanh: sum = std::tanh(sum); break;
                    case Activation::ELU: sum = sum > 0.0f ? sum : std::expm1(sum); break;
                    case Activation::ReLU: sum = std::max(sum, 0.0f); break;
                }
            }
            b[o] = sum;
        }
        std::swap(a, b);
    }
    std::copy(a.begin(), a.begin() + act_size_, out.begin());
}

Action PolicyNet::act(const Tensor& observation) const {
    std::vector<float> out(act_size_);
    forward(observation.view(), out);
    if (std::holds_alternative<BoxSpace>(act_space_)) {
        return Action::continuous(std::move(out));
    }
    return Action::discrete(static_cast<int32_t>(
        std::max_element(out.begin(), out.end()) - out.begin()));
}

} // namespace hne
