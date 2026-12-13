#include <hne/core/normalizer.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hne {

RunningMeanStd::RunningMeanStd(int32_t size) : mean_(size, 0.0), var_(size, 1.0) {}

void RunningMeanStd::update(std::span<const float> rows, int32_t count) {
    const auto n = mean_.size();
    if (count <= 0) return;
    if (rows.size() != n * static_cast<size_t>(count)) {
        throw std::invalid_argument("RunningMeanStd::update: rows don't match size * count");
    }
    std::vector<double> batch_mean(n, 0.0), batch_var(n, 0.0);
    for (int32_t r = 0; r < count; r++) {
        for (size_t i = 0; i < n; i++) batch_mean[i] += rows[r * n + i];
    }
    for (auto& m : batch_mean) m /= count;
    for (int32_t r = 0; r < count; r++) {
        for (size_t i = 0; i < n; i++) {
            double d = rows[r * n + i] - batch_mean[i];
            batch_var[i] += d * d;
        }
    }
    for (auto& v : batch_var) v /= count;

    const double total = count_ + count;
    for (size_t i = 0; i < n; i++) {
        double delta = batch_mean[i] - mean_[i];
        double m2 = var_[i] * count_ + batch_var[i] * count + delta * delta * count_ * count / total;
        mean_[i] += delta * count / total;
        var_[i] = m2 / total;
    }
    count_ = total;
}

void RunningMeanStd::normalize(std::span<float> x, float clip) const {
    if (x.size() != mean_.size()) {
        throw std::invalid_argument("RunningMeanStd::normalize: wrong size");
    }
    for (size_t i = 0; i < x.size(); i++) {
        double v = (x[i] - mean_[i]) / std::sqrt(var_[i] + kEpsilon);
        x[i] = static_cast<float>(std::clamp(v, -static_cast<double>(clip), static_cast<double>(clip)));
    }
}

void to_json(nlohmann::json& j, const RunningMeanStd& r) {
    j = {{"mean", r.mean_}, {"var", r.var_}, {"count", r.count_}};
}

void from_json(const nlohmann::json& j, RunningMeanStd& r) {
    j.at("mean").get_to(r.mean_);
    j.at("var").get_to(r.var_);
    j.at("count").get_to(r.count_);
    if (r.mean_.size() != r.var_.size()) {
        throw std::invalid_argument("RunningMeanStd: mean and var differ in size");
    }
}

} // namespace hne
