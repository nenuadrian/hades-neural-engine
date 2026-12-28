#ifdef HNE_TRAINING

#include <hne/training/trainer.hpp>
#include <hne/training/checkpoint.hpp>
#include <hne/algorithms/ppo.hpp>
#include <filesystem>
#include <format>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

namespace hne {

// ── MLPPolicy implementation (lives here, linked into hne_training) ────────

namespace {

torch::nn::Sequential make_trunk(int32_t in_size, const std::vector<int32_t>& sizes,
                                 Activation activation) {
    torch::nn::Sequential trunk;
    for (int32_t size : sizes) {
        trunk->push_back(torch::nn::Linear(in_size, size));
        switch (activation) {
            case Activation::Tanh: trunk->push_back(torch::nn::Tanh()); break;
            case Activation::ELU: trunk->push_back(torch::nn::ELU()); break;
            case Activation::ReLU: trunk->push_back(torch::nn::ReLU()); break;
        }
        in_size = size;
    }
    return trunk;
}

} // namespace

MLPPolicy::MLPPolicy(const Config& config)
    : action_space_(config.action_space), activation_(config.activation) {

    continuous_ = std::holds_alternative<BoxSpace>(config.action_space);

    shared_ = make_trunk(config.obs_size, config.hidden_sizes, config.activation);
    register_module("shared", shared_);
    if (!config.shared_trunk) {
        critic_trunk_ = make_trunk(config.obs_size, config.hidden_sizes, config.activation);
        register_module("critic_trunk", critic_trunk_);
    }
    const int32_t in_size = config.hidden_sizes.empty() ? config.obs_size : config.hidden_sizes.back();

    int32_t act_size;
    if (continuous_) {
        auto& box = std::get<BoxSpace>(config.action_space);
        act_size = std::accumulate(box.shape.begin(), box.shape.end(),
                                    int32_t{1}, std::multiplies<>());
    } else if (std::holds_alternative<DiscreteSpace>(config.action_space)) {
        act_size = std::get<DiscreteSpace>(config.action_space).n;
    } else {
        auto& mds = std::get<MultiDiscreteSpace>(config.action_space);
        act_size = std::accumulate(mds.nvec.begin(), mds.nvec.end(), int32_t{0});
    }

    actor_head_ = torch::nn::Linear(in_size, act_size);
    register_module("actor_head", actor_head_);

    // Critic head (scalar value)
    critic_head_ = torch::nn::Linear(in_size, 1);
    register_module("critic_head", critic_head_);

    // Log std for continuous actions (learnable parameter)
    if (continuous_) {
        log_std_ = register_parameter("log_std",
            torch::full({act_size}, config.init_log_std));
    }
}

PolicyOutput MLPPolicy::forward(torch::Tensor observation) {
    auto features = shared_->forward(observation);
    auto action_out = actor_head_->forward(features);
    auto value = critic_head_->forward(
        critic_trunk_ ? critic_trunk_->forward(observation) : features);

    PolicyOutput out;
    out.action_logits = action_out;
    out.value = value;
    if (continuous_) {
        out.log_std = log_std_.expand_as(action_out);
    }
    return out;
}

// ── Trainer implementation ─────────────────────────────────────────────────

Trainer::Trainer(const TrainerConfig& config) : config_(config) {}

Trainer::~Trainer() {
    request_stop();
    if (training_thread_.joinable()) {
        training_thread_.join();
    }
}

void Trainer::set_environment_factory(VectorizedEnv::EnvFactory factory) {
    env_factory_ = std::move(factory);
}

void Trainer::set_policy(std::shared_ptr<IPolicy> policy) {
    policy_ = std::move(policy);
}

void Trainer::set_algorithm(std::unique_ptr<IAlgorithm> algorithm) {
    algorithm_ = std::move(algorithm);
}

void Trainer::add_callback(std::shared_ptr<ITrainerCallback> callback) {
    callbacks_.push_back(std::move(callback));
}

void Trainer::train_async() {
    if (state_ != State::Idle && state_ != State::Finished && state_ != State::Error) {
        return;
    }
    stop_requested_ = false;
    if (training_thread_.joinable()) {
        training_thread_.join();
    }
    training_thread_ = std::thread([this]() {
        training_loop();
    });
}

void Trainer::train() {
    stop_requested_ = false;
    training_loop();
}

void Trainer::request_stop() {
    stop_requested_ = true;
}

void Trainer::pause() {
    pause_requested_ = true;
    state_ = State::Paused;
}

void Trainer::resume() {
    pause_requested_ = false;
    state_ = State::Running;
}

Trainer::State Trainer::state() const { return state_; }
int32_t Trainer::current_iteration() const { return current_iteration_; }
int64_t Trainer::total_timesteps() const { return total_timesteps_; }

TrainingMetrics Trainer::latest_metrics() const {
    std::lock_guard lock(metrics_mutex_);
    return latest_metrics_;
}

std::vector<float> Trainer::policy_inputs(const std::vector<Tensor>& raw, bool update) {
    std::vector<float> rows;
    rows.reserve(raw.size() * obs_size_);
    for (const auto& obs : raw) {
        rows.insert(rows.end(), obs.data.begin(), obs.data.end());
    }
    if (config_.normalize_observations) {
        if (update) obs_rms_.update(rows, static_cast<int32_t>(raw.size()));
        for (size_t r = 0; r < raw.size(); r++) {
            obs_rms_.normalize(std::span<float>(rows.data() + r * obs_size_, obs_size_),
                               config_.clip_observations);
        }
    }
    return rows;
}

torch::Tensor Trainer::batch_tensor(std::vector<float>& rows, int32_t count) const {
    return torch::from_blob(rows.data(), {count, obs_size_}, torch::kFloat32).clone();
}

void Trainer::training_loop() {
    try {
        state_ = State::Running;
        if (config_.torch_threads > 0) {
            torch::set_num_threads(config_.torch_threads);
        }

        // Create environments
        envs_ = std::make_unique<VectorizedEnv>(env_factory_, config_.num_envs,
                                                config_.num_threads);
        auto obs_space = envs_->observation_space();
        auto act_space = envs_->action_space();
        obs_size_ = flat_size(obs_space);
        const int32_t n = config_.num_envs;
        const bool continuous = std::holds_alternative<BoxSpace>(act_space);
        if (obs_rms_.size() != obs_size_) obs_rms_ = RunningMeanStd(obs_size_);

        // Create default policy if not set
        if (!policy_) {
            policy_ = std::make_shared<MLPPolicy>(MLPPolicy::Config{
                .obs_size = obs_size_,
                .action_space = act_space,
                .hidden_sizes = config_.hidden_sizes,
                .init_log_std = config_.init_log_std,
                .shared_trunk = config_.shared_trunk,
                .activation = activation_from_string(config_.activation),
            });
        }

        // Create default algorithm if not set
        if (!algorithm_) {
            algorithm_ = std::make_unique<PPO>(config_.ppo);
        }

        if (!resume_path_.empty()) {
            const std::string path = std::exchange(resume_path_, {});
            if (!restore(path)) throw std::runtime_error("can't resume from " + path);
        }

        // Create rollout buffer
        buffer_ = std::make_unique<RolloutBuffer>(RolloutBuffer::Config{
            .buffer_size = config_.rollout_length,
            .num_envs = n,
            .obs_size = obs_size_,
            .action_space = act_space,
            .gamma = config_.gamma,
            .gae_lambda = config_.gae_lambda,
        });

        // Initialize episode tracking
        current_ep_rewards_.assign(n, 0.0f);
        current_ep_lengths_.assign(n, 0);
        discounted_returns_.assign(n, 0.0);

        // Notify callbacks
        for (auto& cb : callbacks_) cb->on_training_start(*this);

        // Reset all environments
        auto observations = envs_->reset_all(config_.seed);
        auto inputs = policy_inputs(observations, true);

        // Training loop
        while (!stop_requested_ &&
               total_timesteps_ < config_.total_timesteps) {

            // Pause handling
            while (pause_requested_ && !stop_requested_) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (stop_requested_) break;

            for (auto& cb : callbacks_) cb->on_rollout_start(*this);
            buffer_->reset();

            // Collect rollout
            for (int32_t step = 0; step < config_.rollout_length; step++) {
                if (stop_requested_) break;

                // Forward pass (no grad)
                torch::Tensor action_tensor, log_prob_tensor, value_tensor;
                {
                    torch::NoGradGuard no_grad;
                    std::lock_guard lock(policy_mutex_);
                    auto out = policy_->forward(batch_tensor(inputs, n));
                    value_tensor = out.value.squeeze(-1).contiguous();

                    if (continuous) {
                        auto mean = out.action_logits;
                        auto log_std = out.log_std;
                        auto std_val = log_std.exp();
                        auto noise = torch::randn_like(mean);
                        action_tensor = (mean + std_val * noise).contiguous();

                        auto diff = action_tensor - mean;
                        log_prob_tensor = (-0.5f * (diff / std_val).pow(2)
                                           - log_std
                                           - 0.5f * std::log(2.0f * M_PI)).sum(1);
                    } else {
                        auto probs = torch::softmax(out.action_logits, 1);
                        action_tensor = probs.multinomial(1).squeeze(1);
                        auto log_probs_all = torch::log_softmax(out.action_logits, 1);
                        log_prob_tensor = log_probs_all.gather(
                            1, action_tensor.unsqueeze(1)).squeeze(1);
                        action_tensor = action_tensor.to(torch::kInt32).contiguous();
                    }
                    log_prob_tensor = log_prob_tensor.contiguous();
                }
                const float* values = value_tensor.data_ptr<float>();
                const float* log_probs = log_prob_tensor.data_ptr<float>();

                // Convert actions to hne::Action and step environments
                std::vector<Action> actions;
                actions.reserve(n);
                if (continuous) {
                    const int32_t act_dim = static_cast<int32_t>(action_tensor.size(1));
                    const float* a = action_tensor.data_ptr<float>();
                    for (int32_t e = 0; e < n; e++) {
                        actions.push_back(Action::continuous(
                            std::vector<float>(a + e * act_dim, a + (e + 1) * act_dim)));
                    }
                } else {
                    const int32_t* a = action_tensor.data_ptr<int32_t>();
                    for (int32_t e = 0; e < n; e++) {
                        actions.push_back(Action::discrete(a[e]));
                    }
                }

                auto results = envs_->step_all(actions);

                // Rewards as the critic learns them: scaled, and with the value
                // of the state a time limit cut off added back in.
                std::vector<float> rewards(n);
                for (int32_t e = 0; e < n; e++) {
                    rewards[e] = results[e].reward;
                    if (config_.normalize_rewards) {
                        discounted_returns_[e] = discounted_returns_[e] * config_.gamma + results[e].reward;
                    }
                }
                if (config_.normalize_rewards) {
                    std::vector<float> rows(discounted_returns_.begin(), discounted_returns_.end());
                    ret_rms_.update(rows, n);
                    const double sd = std::sqrt(ret_rms_.var()[0] + RunningMeanStd::kEpsilon);
                    for (auto& r : rewards) {
                        r = static_cast<float>(std::clamp(r / sd, -static_cast<double>(config_.clip_rewards),
                                                          static_cast<double>(config_.clip_rewards)));
                    }
                }
                std::vector<int32_t> cut;
                std::vector<Tensor> cut_obs;
                for (int32_t e = 0; e < n; e++) {
                    if (results[e].truncated && !results[e].terminated &&
                        results[e].final_observation.numel() == obs_size_) {
                        cut.push_back(e);
                        cut_obs.push_back(results[e].final_observation);
                    }
                }
                if (!cut.empty()) {
                    auto rows = policy_inputs(cut_obs, false);
                    torch::NoGradGuard no_grad;
                    std::lock_guard lock(policy_mutex_);
                    auto v = policy_->forward(batch_tensor(rows, static_cast<int32_t>(cut.size())))
                                 .value.squeeze(-1).contiguous();
                    for (size_t k = 0; k < cut.size(); k++) {
                        rewards[cut[k]] += config_.gamma * v.data_ptr<float>()[k];
                    }
                }

                // Store transitions
                for (int32_t e = 0; e < n; e++) {
                    Tensor stored(std::vector<float>(inputs.begin() + e * obs_size_,
                                                     inputs.begin() + (e + 1) * obs_size_),
                                  {obs_size_});
                    const bool ended = results[e].terminated || results[e].truncated;
                    buffer_->add(stored, actions[e], rewards[e], ended, values[e], log_probs[e]);

                    // Episode tracking, in the environment's own rewards
                    current_ep_rewards_[e] += results[e].reward;
                    current_ep_lengths_[e]++;
                    if (ended) {
                        episode_rewards_.push_back(current_ep_rewards_[e]);
                        episode_lengths_.push_back(static_cast<float>(current_ep_lengths_[e]));
                        current_ep_rewards_[e] = 0.0f;
                        current_ep_lengths_[e] = 0;
                        discounted_returns_[e] = 0.0;
                    }

                    // Auto-reset already handled by VectorizedEnv
                    observations[e] = std::move(results[e].observation);
                }
                inputs = policy_inputs(observations, true);

                total_timesteps_ += n;
                for (auto& cb : callbacks_) cb->on_step(*this, total_timesteps_);
            }

            if (stop_requested_) break;

            // Compute last values for GAE bootstrap
            std::vector<float> last_values(n);
            {
                torch::NoGradGuard no_grad;
                std::lock_guard lock(policy_mutex_);
                auto v = policy_->forward(batch_tensor(inputs, n)).value.squeeze(-1).contiguous();
                std::copy(v.data_ptr<float>(), v.data_ptr<float>() + n, last_values.begin());
            }

            buffer_->compute_returns_and_advantages(last_values);

            for (auto& cb : callbacks_) cb->on_rollout_end(*this);

            // PPO update
            AlgorithmMetrics algo_metrics;
            {
                std::lock_guard lock(policy_mutex_);
                algo_metrics = algorithm_->update(*policy_, *buffer_);
            }

            current_iteration_++;

            // Update metrics
            {
                std::lock_guard lock(metrics_mutex_);
                latest_metrics_.iteration = current_iteration_;
                latest_metrics_.total_timesteps = total_timesteps_;
                latest_metrics_.algorithm_metrics = algo_metrics.scalars;

                if (!episode_rewards_.empty()) {
                    latest_metrics_.mean_episode_reward =
                        std::accumulate(episode_rewards_.begin(),
                                        episode_rewards_.end(), 0.0f) /
                        episode_rewards_.size();
                    latest_metrics_.mean_episode_length =
                        std::accumulate(episode_lengths_.begin(),
                                        episode_lengths_.end(), 0.0f) /
                        episode_lengths_.size();
                    episode_rewards_.clear();
                    episode_lengths_.clear();
                }
            }

            for (auto& cb : callbacks_) cb->on_update(*this, latest_metrics_);

            // Evaluation
            if (config_.eval_interval > 0 &&
                current_iteration_ % config_.eval_interval == 0) {
                run_evaluation();
            }

            // Checkpointing
            if (config_.checkpoint_interval > 0 &&
                current_iteration_ % config_.checkpoint_interval == 0) {
                std::filesystem::create_directories(config_.checkpoint_dir);
                auto path = std::format("{}/checkpoint_{}.pt",
                                        config_.checkpoint_dir, current_iteration_.load());
                save_checkpoint(path);
                for (auto& cb : callbacks_) cb->on_checkpoint(*this, path);
            }
        }

        for (auto& cb : callbacks_) cb->on_training_end(*this);
        state_ = State::Finished;

    } catch (const std::exception& e) {
        std::cerr << "[HNE] Training error: " << e.what() << std::endl;
        state_ = State::Error;
    }
}

void Trainer::run_evaluation() {
    if (!env_factory_) return;

    float total_reward = 0.0f;
    float total_length = 0.0f;

    for (int32_t ep = 0; ep < config_.eval_episodes; ep++) {
        auto eval_env = env_factory_();
        auto result = evaluate(*eval_env, true);
        total_reward += result.total_reward;
        total_length += result.episode_length;
    }

    float mean_reward = total_reward / config_.eval_episodes;
    float mean_length = total_length / config_.eval_episodes;

    for (auto& cb : callbacks_) {
        cb->on_evaluation(*this, mean_reward, mean_length);
    }
}

Trainer::EvalResult Trainer::evaluate(IEnvironment& eval_env, bool deterministic,
                                       int32_t max_steps) {
    auto obs = eval_env.reset();
    if (obs_size_ == 0) obs_size_ = obs.numel();
    float total_reward = 0.0f;
    int32_t steps = 0;
    const bool continuous = std::holds_alternative<BoxSpace>(eval_env.action_space());

    for (int32_t step = 0; step < max_steps; step++) {
        torch::Tensor action_t;
        {
            auto rows = policy_inputs({obs}, false);
            torch::NoGradGuard no_grad;
            std::lock_guard lock(policy_mutex_);
            auto out = policy_->forward(batch_tensor(rows, 1));

            if (continuous) {
                if (deterministic) {
                    action_t = out.action_logits;
                } else {
                    auto std_val = out.log_std.exp();
                    action_t = out.action_logits + std_val * torch::randn_like(out.action_logits);
                }
                action_t = action_t.contiguous();
            } else {
                if (deterministic) {
                    action_t = out.action_logits.argmax(1);
                } else {
                    auto probs = torch::softmax(out.action_logits, 1);
                    action_t = probs.multinomial(1).squeeze(1);
                }
                action_t = action_t.to(torch::kInt32).contiguous();
            }
        }

        Action action;
        if (continuous) {
            const float* a = action_t.data_ptr<float>();
            action = Action::continuous(std::vector<float>(a, a + action_t.size(1)));
        } else {
            action = Action::discrete(action_t.data_ptr<int32_t>()[0]);
        }

        auto result = eval_env.step(action);
        total_reward += result.reward;
        obs = result.observation;
        steps++;

        if (result.terminated || result.truncated) break;
    }

    return EvalResult{
        .total_reward = total_reward,
        .episode_length = steps,
    };
}

RunningMeanStd Trainer::observation_normalizer() const {
    return config_.normalize_observations ? obs_rms_ : RunningMeanStd{};
}

nlohmann::json Trainer::policy_meta() const {
    nlohmann::json meta;
    if (auto* mlp = dynamic_cast<const MLPPolicy*>(policy_.get())) {
        meta["activation"] = to_string(mlp->activation());
    }
    if (config_.normalize_observations) {
        meta["obs_norm"] = obs_rms_;
        meta["clip_observations"] = config_.clip_observations;
    }
    return meta;
}

bool Trainer::save_checkpoint(const std::string& path) const {
    if (!policy_ || !algorithm_) return false;
    auto* ppo = dynamic_cast<PPO*>(algorithm_.get());
    if (!ppo || !ppo->optimizer()) return false;

    std::lock_guard lock(policy_mutex_);
    return checkpoint::save(path, *policy_, *ppo->optimizer(),
        CheckpointData{
            .iteration = current_iteration_.load(),
            .total_timesteps = total_timesteps_.load(),
            .config = config_,
            .normalizers = {{"obs", obs_rms_}, {"ret", ret_rms_}},
        });
}

bool Trainer::load_checkpoint(const std::string& path) {
    if (!policy_ || !algorithm_) {
        if (!std::filesystem::exists(path)) return false;
        resume_path_ = path;
        return true;
    }
    return restore(path);
}

bool Trainer::restore(const std::string& path) {
    auto* ppo = dynamic_cast<PPO*>(algorithm_.get());
    if (!ppo) return false;

    CheckpointData data;
    {
        std::lock_guard lock(policy_mutex_);
        ppo->ensure_optimizer(*policy_);
        if (!checkpoint::load(path, *policy_, *ppo->optimizer(), data)) return false;
    }

    // The settings stay this trainer's, so a run can go on for longer.
    current_iteration_ = data.iteration;
    total_timesteps_ = data.total_timesteps;
    if (data.normalizers.contains("obs")) data.normalizers.at("obs").get_to(obs_rms_);
    if (data.normalizers.contains("ret")) data.normalizers.at("ret").get_to(ret_rms_);
    return true;
}

bool Trainer::export_policy(const std::string& path) const {
    if (!policy_ || !envs_) return false;
    std::lock_guard lock(policy_mutex_);
    return checkpoint::export_policy(
        path, *policy_,
        envs_->observation_space(),
        envs_->action_space(),
        flat_size(envs_->observation_space()),
        policy_meta());
}

bool Trainer::export_policy_json(const std::string& path) const {
    if (!policy_ || !envs_) return false;
    std::lock_guard lock(policy_mutex_);
    return checkpoint::export_policy_json(
        path, *policy_,
        envs_->observation_space(),
        envs_->action_space(),
        flat_size(envs_->observation_space()),
        policy_meta());
}

} // namespace hne

#endif // HNE_TRAINING
