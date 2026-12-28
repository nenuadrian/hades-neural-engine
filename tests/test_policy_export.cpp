#include <hne/core/policy.hpp>
#include <hne/core/policy_net.hpp>
#include <hne/training/checkpoint.hpp>
#include <hne/training/trainer.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>

using namespace hne;

namespace {

const SpaceSpec kObs = BoxSpace{.shape = {5}, .low = {}, .high = {}};
const SpaceSpec kAct = BoxSpace{.shape = {3}, .low = {-1, -1, -1}, .high = {1, 1, 1}};

// Each row of `obs` through the policy's actor, as LibTorch computes it.
std::vector<float> torch_means(MLPPolicy& policy, const std::vector<float>& rows, int32_t count,
                               const RunningMeanStd* norm, float clip) {
    std::vector<float> in = rows;
    if (norm) {
        for (int32_t r = 0; r < count; r++) norm->normalize(std::span<float>(in.data() + r * 5, 5), clip);
    }
    torch::NoGradGuard no_grad;
    auto out = policy.forward(torch::from_blob(in.data(), {count, 5}, torch::kFloat32).clone());
    auto mean = out.action_logits.contiguous();
    return std::vector<float>(mean.data_ptr<float>(), mean.data_ptr<float>() + mean.numel());
}

}  // namespace

TEST(PolicyExportTest, PolicyNetMatchesLibTorch) {
    for (bool shared : {true, false}) {
        for (auto activation : {Activation::Tanh, Activation::ELU, Activation::ReLU}) {
            torch::manual_seed(7);
            MLPPolicy policy(MLPPolicy::Config{
                .obs_size = 5, .action_space = kAct, .hidden_sizes = {16, 8},
                .shared_trunk = shared, .activation = activation});

            RunningMeanStd norm(5);
            std::mt19937 rng(3);
            std::normal_distribution<float> d(2.0f, 3.0f);
            std::vector<float> rows(5 * 6);
            for (auto& x : rows) x = d(rng);
            norm.update(rows, 6);

            const std::string path = "test_policy_export.json";
            nlohmann::json meta = {{"activation", to_string(activation)},
                                   {"obs_norm", norm}, {"clip_observations", 5.0f}};
            ASSERT_TRUE(checkpoint::export_policy_json(path, policy, kObs, kAct, 5, meta));
            auto net = PolicyNet::load(path);
            std::filesystem::remove(path);

            auto expected = torch_means(policy, rows, 6, &norm, 5.0f);
            for (int r = 0; r < 6; r++) {
                std::vector<float> out(3);
                net.forward(std::span<const float>(rows.data() + r * 5, 5), out);
                for (int k = 0; k < 3; k++) {
                    EXPECT_NEAR(out[k], expected[r * 3 + k], 1e-5)
                        << "shared " << shared << " activation " << to_string(activation);
                }
            }
        }
    }
}

TEST(PolicyExportTest, SeparateCriticHasItsOwnTrunk) {
    MLPPolicy split(MLPPolicy::Config{.obs_size = 5, .action_space = kAct, .hidden_sizes = {8},
                                      .shared_trunk = false});
    MLPPolicy shared(MLPPolicy::Config{.obs_size = 5, .action_space = kAct, .hidden_sizes = {8}});
    auto has = [](MLPPolicy& p, const std::string& prefix) {
        for (const auto& kv : p.named_parameters()) {
            if (kv.key().rfind(prefix, 0) == 0) return true;
        }
        return false;
    };
    EXPECT_TRUE(has(split, "critic_trunk."));
    EXPECT_FALSE(has(shared, "critic_trunk."));
    EXPECT_TRUE(has(shared, "shared."));
}

namespace {

// Reach a target value: the action is added to a 1-D position, the reward is
// minus the distance to a target given in the observation (scaled up by 100,
// so normalisation matters), and the episode is cut at 20 steps.
class ReachEnv : public IEnvironment {
public:
    SpaceSpec observation_space() const override { return BoxSpace{.shape = {2}, .low = {}, .high = {}}; }
    SpaceSpec action_space() const override { return BoxSpace{.shape = {1}, .low = {-1}, .high = {1}}; }

    Tensor reset(int32_t seed = -1) override {
        if (seed >= 0) rng_.seed(seed);
        pos_ = 0.0f;
        target_ = std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng_);
        t_ = 0;
        return obs();
    }

    StepResult step(const Action& action) override {
        pos_ += 0.2f * std::clamp(action.as_continuous()[0], -1.0f, 1.0f);
        t_++;
        StepResult r;
        r.reward = -std::abs(pos_ - target_);
        r.truncated = t_ >= 20;
        r.observation = obs();
        return r;
    }

private:
    Tensor obs() const { return Tensor::from_flat({100.0f * pos_, 100.0f * target_}); }
    std::mt19937 rng_{1};
    float pos_ = 0.0f, target_ = 0.0f;
    int t_ = 0;
};

}  // namespace

TEST(TrainerTest, LearnsWithThreadsAndNormalisationAndExports) {
    TrainerConfig config;
    config.num_envs = 8;
    config.num_threads = 4;
    config.rollout_length = 64;
    config.total_timesteps = 8 * 64 * 60;
    config.eval_interval = 0;
    config.checkpoint_interval = 0;
    config.hidden_sizes = {32, 32};
    config.normalize_observations = true;
    config.normalize_rewards = true;
    config.shared_trunk = false;
    config.activation = "elu";
    config.init_log_std = -0.5f;
    config.ppo.mini_batch_size = 128;
    config.ppo.entropy_coeff = 0.0f;
    config.ppo.num_epochs = 5;

    Trainer trainer(config);
    trainer.set_environment_factory([] { return std::make_unique<ReachEnv>(); });
    trainer.train();
    ASSERT_EQ(trainer.state(), Trainer::State::Finished);

    auto norm = trainer.observation_normalizer();
    EXPECT_EQ(norm.size(), 2);
    EXPECT_GT(norm.var()[1], 100.0);  // the targets' raw spread, before normalising

    // The exported net, without LibTorch, reaches its targets.
    const std::string path = "test_trainer_export.json";
    ASSERT_TRUE(trainer.export_policy_json(path));
    auto net = PolicyNet::load(path);
    std::filesystem::remove(path);

    ReachEnv env;
    float final_distance = 0.0f;
    for (int ep = 0; ep < 10; ep++) {
        auto obs = env.reset(100 + ep);
        StepResult r;
        for (int t = 0; t < 20; t++) {
            r = env.step(net.act(obs));
            obs = r.observation;
        }
        final_distance += -r.reward;
    }
    // Standing still would leave it about 0.5 away on average.
    EXPECT_LT(final_distance / 10, 0.15f);
}

namespace {

TrainerConfig reach_config(int64_t steps) {
    TrainerConfig config;
    config.num_envs = 4;
    config.rollout_length = 32;
    config.total_timesteps = steps;
    config.eval_interval = 0;
    config.checkpoint_interval = 0;
    config.hidden_sizes = {16};
    config.normalize_observations = true;
    config.normalize_rewards = true;
    return config;
}

std::string exported(const Trainer& trainer) {
    const std::string path = "test_resume_export.json";
    EXPECT_TRUE(trainer.export_policy_json(path));
    std::ifstream file(path);
    std::string text{std::istreambuf_iterator<char>(file), {}};
    file.close();
    std::filesystem::remove(path);
    return text;
}

}  // namespace

TEST(TrainerTest, ResumesFromACheckpoint) {
    const std::string path = "test_resume.pt";
    Trainer first(reach_config(4 * 32 * 5));
    first.set_environment_factory([] { return std::make_unique<ReachEnv>(); });
    first.train();
    ASSERT_EQ(first.state(), Trainer::State::Finished);
    ASSERT_TRUE(first.save_checkpoint(path));

    struct AtStart : ITrainerCallback {
        void on_training_start(const Trainer& trainer) override {
            steps = trainer.total_timesteps();
            policy = exported(trainer);
        }
        int64_t steps = -1;
        std::string policy;
    };
    auto start = std::make_shared<AtStart>();
    Trainer second(reach_config(4 * 32 * 8));
    second.set_environment_factory([] { return std::make_unique<ReachEnv>(); });
    second.add_callback(start);
    ASSERT_TRUE(second.load_checkpoint(path));
    second.train();
    std::filesystem::remove(path);

    EXPECT_EQ(second.state(), Trainer::State::Finished);
    EXPECT_EQ(start->steps, 4 * 32 * 5);
    EXPECT_EQ(start->policy, exported(first));
    EXPECT_EQ(second.total_timesteps(), 4 * 32 * 8);
    EXPECT_EQ(second.current_iteration(), 8);
    EXPECT_NE(exported(second), exported(first));
}

TEST(TrainerTest, RefusesACheckpointThatIsMissing) {
    Trainer trainer(reach_config(128));
    EXPECT_FALSE(trainer.load_checkpoint("no-such-checkpoint.pt"));
}

TEST(CheckpointTest, KeepsTheStateOfAdam) {
    const MLPPolicy::Config shape{.obs_size = 5, .action_space = kAct, .hidden_sizes = {8}};
    const auto step = [](MLPPolicy& policy, torch::optim::Adam& adam, float scale) {
        adam.zero_grad();
        policy.forward(torch::full({4, 5}, scale)).action_logits.pow(2).sum().backward();
        adam.step();
    };
    torch::manual_seed(3);
    MLPPolicy policy(shape);
    torch::optim::Adam adam(policy.parameters(), torch::optim::AdamOptions(0.01));
    for (float scale : {1.0f, 2.0f, -1.0f}) step(policy, adam, scale);

    const std::string path = "test_adam.pt";
    ASSERT_TRUE(checkpoint::save(path, policy, adam, {}));
    MLPPolicy copy(shape);
    torch::optim::Adam copied(copy.parameters(), torch::optim::AdamOptions(0.01));
    CheckpointData data;
    ASSERT_TRUE(checkpoint::load(path, copy, copied, data));
    std::filesystem::remove(path);

    step(policy, adam, 0.5f);
    step(copy, copied, 0.5f);
    const auto expected = policy.parameters();
    const auto got = copy.parameters();
    for (size_t i = 0; i < expected.size(); i++) {
        EXPECT_TRUE(torch::allclose(expected[i], got[i]));
    }
}
