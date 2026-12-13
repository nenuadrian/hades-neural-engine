#include <hne/core/environment.hpp>
#include <hne/core/normalizer.hpp>
#include <hne/core/policy_net.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <set>
#include <thread>

using namespace hne;

// ── RunningMeanStd ─────────────────────────────────────────────────────────

TEST(RunningMeanStdTest, MatchesTwoPassOverBatches) {
    RunningMeanStd rms(2);
    std::vector<float> all;
    for (int b = 0; b < 4; b++) {
        std::vector<float> rows;
        for (int r = 0; r < 5; r++) {
            float x = static_cast<float>(b * 5 + r);
            rows.push_back(x);
            rows.push_back(10.0f - 2.0f * x);
            all.push_back(x);
        }
        rms.update(rows, 5);
    }
    double mean = 0, var = 0;
    for (float x : all) mean += x;
    mean /= all.size();
    for (float x : all) var += (x - mean) * (x - mean);
    var /= all.size();
    // The prior count of 1e-4 pulls the result by about that much.
    EXPECT_NEAR(rms.mean()[0], mean, 1e-3);
    EXPECT_NEAR(rms.var()[0], var, 1e-2);
    EXPECT_NEAR(rms.mean()[1], 10.0 - 2.0 * mean, 1e-3);
    EXPECT_NEAR(rms.var()[1], 4.0 * var, 4e-2);
}

TEST(RunningMeanStdTest, NormalizesAndClips) {
    RunningMeanStd rms(1);
    rms.update(std::vector<float>{-1.0f, 1.0f}, 2);  // mean ~0, var ~1
    std::vector<float> x{1.0f};
    rms.normalize(x, 10.0f);
    EXPECT_NEAR(x[0], 1.0f, 1e-3);
    std::vector<float> far{100.0f};
    rms.normalize(far, 5.0f);
    EXPECT_FLOAT_EQ(far[0], 5.0f);
}

TEST(RunningMeanStdTest, JsonRoundTrip) {
    RunningMeanStd rms(3);
    rms.update(std::vector<float>{1, 2, 3, 4, 5, 6}, 2);
    nlohmann::json j = rms;
    RunningMeanStd back = j.get<RunningMeanStd>();
    EXPECT_EQ(back.size(), 3);
    EXPECT_DOUBLE_EQ(back.mean()[2], rms.mean()[2]);
    EXPECT_DOUBLE_EQ(back.var()[1], rms.var()[1]);
    EXPECT_DOUBLE_EQ(back.count(), rms.count());
}

TEST(RunningMeanStdTest, RefusesRowsOfTheWrongSize) {
    RunningMeanStd rms(3);
    EXPECT_THROW(rms.update(std::vector<float>{1, 2}, 1), std::invalid_argument);
    rms.update(std::vector<float>{1, 2, 3}, 1);
    EXPECT_EQ(rms.size(), 3);
}

// ── VectorizedEnv ──────────────────────────────────────────────────────────

namespace {

// Counts its own steps and ends after `limit` of them, truncated; its
// observation is {id, steps}. It notes the threads that stepped it.
class CountingEnv : public IEnvironment {
public:
    CountingEnv(int id, int limit, std::set<std::thread::id>* threads, std::mutex* m)
        : id_(id), limit_(limit), threads_(threads), m_(m) {}

    SpaceSpec observation_space() const override { return BoxSpace{.shape = {2}}; }
    SpaceSpec action_space() const override { return DiscreteSpace{.n = 2}; }

    Tensor reset(int32_t = -1) override {
        steps_ = 0;
        return Tensor::from_flat({static_cast<float>(id_), 0.0f});
    }

    StepResult step(const Action& action) override {
        {
            std::lock_guard lock(*m_);
            threads_->insert(std::this_thread::get_id());
        }
        steps_++;
        StepResult r;
        r.observation = Tensor::from_flat({static_cast<float>(id_), static_cast<float>(steps_)});
        r.reward = static_cast<float>(action.as_discrete());
        r.truncated = steps_ >= limit_;
        return r;
    }

private:
    int id_;
    int limit_;
    int steps_ = 0;
    std::set<std::thread::id>* threads_;
    std::mutex* m_;
};

}  // namespace

TEST(VectorizedEnvTest, ThreadsKeepEachEnvironmentInItsPlace) {
    std::set<std::thread::id> threads;
    std::mutex m;
    std::atomic<int> next{0};
    VectorizedEnv envs([&] { return std::make_unique<CountingEnv>(next++, 3, &threads, &m); }, 8, 4);
    EXPECT_EQ(envs.num_threads(), 4);
    auto obs = envs.reset_all();
    for (int e = 0; e < 8; e++) EXPECT_FLOAT_EQ(obs[e][0], static_cast<float>(e));

    std::vector<Action> actions;
    for (int e = 0; e < 8; e++) actions.push_back(Action::discrete(e % 2));
    for (int step = 1; step <= 2; step++) {
        auto results = envs.step_all(actions);
        for (int e = 0; e < 8; e++) {
            EXPECT_FLOAT_EQ(results[e].observation[0], static_cast<float>(e));
            EXPECT_FLOAT_EQ(results[e].observation[1], static_cast<float>(step));
            EXPECT_FLOAT_EQ(results[e].reward, static_cast<float>(e % 2));
            EXPECT_EQ(results[e].final_observation.numel(), 0);
        }
    }
    EXPECT_GT(threads.size(), 1u);
}

TEST(VectorizedEnvTest, KeepsTheLastObservationWhenItResets) {
    std::set<std::thread::id> threads;
    std::mutex m;
    std::atomic<int> next{0};
    VectorizedEnv envs([&] { return std::make_unique<CountingEnv>(next++, 2, &threads, &m); }, 3, 2);
    envs.reset_all();
    std::vector<Action> actions(3, Action::discrete(0));
    envs.step_all(actions);
    auto results = envs.step_all(actions);  // the second step ends each episode
    for (int e = 0; e < 3; e++) {
        EXPECT_TRUE(results[e].truncated);
        ASSERT_EQ(results[e].final_observation.numel(), 2);
        EXPECT_FLOAT_EQ(results[e].final_observation[1], 2.0f);
        EXPECT_FLOAT_EQ(results[e].observation[1], 0.0f);  // the new episode's first
    }
}

TEST(VectorizedEnvTest, OneThreadStepsOnTheCaller) {
    std::set<std::thread::id> threads;
    std::mutex m;
    VectorizedEnv envs([&] { return std::make_unique<CountingEnv>(0, 5, &threads, &m); }, 4);
    EXPECT_EQ(envs.num_threads(), 1);
    envs.reset_all();
    envs.step_all(std::vector<Action>(4, Action::discrete(1)));
    ASSERT_EQ(threads.size(), 1u);
    EXPECT_EQ(*threads.begin(), std::this_thread::get_id());
}

// ── PolicyNet ──────────────────────────────────────────────────────────────

namespace {

nlohmann::json tiny_policy(const std::string& activation, bool normalize) {
    // 2 inputs -> 2 hidden -> 1 output.
    nlohmann::json j = {
        {"format", "hne_policy_json_v1"},
        {"obs_space", {{"type", "box"}, {"shape", {2}}, {"low", nlohmann::json::array()}, {"high", nlohmann::json::array()}}},
        {"act_space", {{"type", "box"}, {"shape", {1}}, {"low", {-1}}, {"high", {1}}}},
        {"obs_size", 2},
        {"activation", activation},
        {"layers", {
            {{"in", 2}, {"out", 2}, {"weight", {1.0, -1.0, 0.5, 2.0}}, {"bias", {0.0, -1.0}}},
            {{"in", 2}, {"out", 1}, {"weight", {1.0, 1.0}}, {"bias", {0.25}}},
        }},
    };
    if (normalize) {
        j["obs_norm"] = {{"mean", {1.0, 0.0}}, {"var", {4.0, 1.0}}, {"count", 10.0}};
        j["clip_observations"] = 10.0;
    }
    return j;
}

}  // namespace

TEST(PolicyNetTest, MatchesTheLayersByHand) {
    auto net = PolicyNet::from_json(tiny_policy("tanh", false));
    EXPECT_EQ(net.obs_size(), 2);
    EXPECT_EQ(net.act_size(), 1);
    std::vector<float> obs{0.5f, 0.25f}, out(1);
    net.forward(obs, out);
    const float h0 = std::tanh(0.5f - 0.25f);
    const float h1 = std::tanh(0.25f + 0.5f - 1.0f);
    EXPECT_NEAR(out[0], h0 + h1 + 0.25f, 1e-6);
}

TEST(PolicyNetTest, NormalizesBeforeTheFirstLayer) {
    auto net = PolicyNet::from_json(tiny_policy("relu", true));
    std::vector<float> obs{3.0f, 0.5f}, out(1);  // normalised: {1, 0.5}
    net.forward(obs, out);
    const float h0 = std::max(1.0f - 0.5f, 0.0f);
    const float h1 = std::max(0.5f + 1.0f - 1.0f, 0.0f);
    EXPECT_NEAR(out[0], h0 + h1 + 0.25f, 1e-4);
}

TEST(PolicyNetTest, EluBelowZero) {
    auto net = PolicyNet::from_json(tiny_policy("elu", false));
    std::vector<float> obs{0.0f, 0.0f}, out(1);
    net.forward(obs, out);
    EXPECT_NEAR(out[0], 0.0f + std::expm1(-1.0f) + 0.25f, 1e-6);
}

TEST(PolicyNetTest, RefusesLayersThatDontChain) {
    auto j = tiny_policy("tanh", false);
    j["layers"][1]["in"] = 3;
    EXPECT_THROW(PolicyNet::from_json(j), std::runtime_error);
    // The same export with its sizes intact loads.
    EXPECT_NO_THROW(PolicyNet::from_json(tiny_policy("tanh", false)));
}

TEST(PolicyNetTest, DiscreteActIsTheLargestLogit) {
    auto j = tiny_policy("tanh", false);
    j["act_space"] = {{"type", "discrete"}, {"n", 2}};
    j["layers"][1] = {{"in", 2}, {"out", 2}, {"weight", {1.0, 0.0, -1.0, 0.0}}, {"bias", {0.0, 0.0}}};
    auto net = PolicyNet::from_json(j);
    EXPECT_EQ(net.act(Tensor::from_flat({1.0f, 0.0f})).as_discrete(), 0);
    EXPECT_EQ(net.act(Tensor::from_flat({-1.0f, 0.0f})).as_discrete(), 1);
}
