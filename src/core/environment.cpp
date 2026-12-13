#include <hne/core/environment.hpp>

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace hne {

// A fixed set of threads that run one job over [0, n) at a time, each thread
// taking a contiguous slice, while the caller takes the first slice itself.
class VectorizedEnv::Pool {
public:
    explicit Pool(int32_t threads) {
        for (int32_t t = 1; t < threads; t++) {
            workers_.emplace_back([this, t] { work(t); });
        }
    }

    ~Pool() {
        {
            std::lock_guard lock(mutex_);
            quit_ = true;
        }
        start_.notify_all();
        for (auto& w : workers_) w.join();
    }

    [[nodiscard]] int32_t threads() const { return static_cast<int32_t>(workers_.size()) + 1; }

    // Calls job(i) for i in [0, n), split among the threads, and returns once
    // all are done. The first exception a slice throws is rethrown here.
    void run(int32_t n, const std::function<void(int32_t)>& job) {
        {
            std::lock_guard lock(mutex_);
            job_ = &job;
            n_ = n;
            pending_ = static_cast<int32_t>(workers_.size());
            error_ = nullptr;
            generation_++;
        }
        start_.notify_all();
        slice(0, job);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
        job_ = nullptr;
        if (error_) std::rethrow_exception(error_);
    }

private:
    void slice(int32_t t, const std::function<void(int32_t)>& job) {
        const int32_t k = threads();
        const int32_t begin = static_cast<int32_t>(static_cast<int64_t>(n_) * t / k);
        const int32_t end = static_cast<int32_t>(static_cast<int64_t>(n_) * (t + 1) / k);
        try {
            for (int32_t i = begin; i < end; i++) job(i);
        } catch (...) {
            std::lock_guard lock(mutex_);
            if (!error_) error_ = std::current_exception();
        }
    }

    void work(int32_t t) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(int32_t)>* job;
            {
                std::unique_lock lock(mutex_);
                start_.wait(lock, [&] { return quit_ || generation_ != seen; });
                if (quit_) return;
                seen = generation_;
                job = job_;
            }
            slice(t, *job);
            {
                std::lock_guard lock(mutex_);
                if (--pending_ == 0) done_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    const std::function<void(int32_t)>* job_ = nullptr;
    int32_t n_ = 0;
    int32_t pending_ = 0;
    uint64_t generation_ = 0;
    bool quit_ = false;
    std::exception_ptr error_;
};

VectorizedEnv::VectorizedEnv(EnvFactory factory, int32_t num_envs, int32_t num_threads) {
    envs_.reserve(num_envs);
    for (int32_t i = 0; i < num_envs; i++) {
        envs_.push_back(factory());
    }
    obs_space_ = envs_[0]->observation_space();
    act_space_ = envs_[0]->action_space();
    const int32_t threads = std::clamp(num_threads, 1, std::max(num_envs, 1));
    if (threads > 1) {
        pool_ = std::make_unique<Pool>(threads);
    }
}

VectorizedEnv::~VectorizedEnv() = default;

int32_t VectorizedEnv::num_envs() const {
    return static_cast<int32_t>(envs_.size());
}

int32_t VectorizedEnv::num_threads() const {
    return pool_ ? pool_->threads() : 1;
}

SpaceSpec VectorizedEnv::observation_space() const { return obs_space_; }
SpaceSpec VectorizedEnv::action_space() const { return act_space_; }

std::vector<Tensor> VectorizedEnv::reset_all(int32_t seed) {
    std::vector<Tensor> observations(envs_.size());
    auto job = [&](int32_t i) {
        observations[i] = envs_[i]->reset(seed >= 0 ? seed + i : -1);
    };
    if (pool_) {
        pool_->run(num_envs(), job);
    } else {
        for (int32_t i = 0; i < num_envs(); i++) job(i);
    }
    return observations;
}

std::vector<StepResult> VectorizedEnv::step_all(const std::vector<Action>& actions) {
    std::vector<StepResult> results(envs_.size());
    auto job = [&](int32_t i) {
        auto result = envs_[i]->step(actions[i]);
        if (result.terminated || result.truncated) {
            result.final_observation = std::move(result.observation);
            result.observation = envs_[i]->reset();
        }
        results[i] = std::move(result);
    };
    if (pool_) {
        pool_->run(num_envs(), job);
    } else {
        for (int32_t i = 0; i < num_envs(); i++) job(i);
    }
    return results;
}

} // namespace hne
