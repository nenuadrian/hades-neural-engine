#pragma once

#include <cstdint>
#include <span>
#include <vector>
#include <nlohmann/json.hpp>

namespace hne {

// Running mean and variance of a vector, merged batch by batch (Chan et al.),
// for normalising observations while training and in the same way at runtime.
// Plain C++, so a game can apply it without LibTorch.
class RunningMeanStd {
public:
    RunningMeanStd() = default;
    explicit RunningMeanStd(int32_t size);

    // Folds in `count` rows of `size()` values, laid out one row after another.
    void update(std::span<const float> rows, int32_t count);

    // (x - mean) / sqrt(var + epsilon), each value then clamped to [-clip, clip].
    void normalize(std::span<float> x, float clip) const;

    [[nodiscard]] int32_t size() const { return static_cast<int32_t>(mean_.size()); }
    [[nodiscard]] double count() const { return count_; }
    [[nodiscard]] const std::vector<double>& mean() const { return mean_; }
    [[nodiscard]] const std::vector<double>& var() const { return var_; }

    static constexpr double kEpsilon = 1e-8;

    friend void to_json(nlohmann::json& j, const RunningMeanStd& r);
    friend void from_json(const nlohmann::json& j, RunningMeanStd& r);

private:
    std::vector<double> mean_;
    std::vector<double> var_;
    double count_ = 1e-4;
};

} // namespace hne
