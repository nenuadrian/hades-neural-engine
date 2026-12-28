# Training

## Enable Training

Training support is compiled behind `HNE_BUILD_TRAINING` and the `HNE_TRAINING` define. This keeps the core API usable even when LibTorch is unavailable.

```bash
cmake -B build \
    -DHNE_BUILD_TRAINING=ON \
    -DCMAKE_PREFIX_PATH=/path/to/libtorch
```

## Configure A Trainer

`hne::TrainerConfig` controls rollout collection, PPO settings, evaluation cadence, checkpoint output, and seeding.

Common knobs include:

- `num_envs` for parallel environment instances, and `num_threads` for the threads that step them
- `torch_threads` for LibTorch's own threads while the network runs
- `rollout_length`, `gamma`, and `gae_lambda` for rollout and return calculation
- `total_timesteps` for the overall training budget
- `eval_interval` and `eval_episodes` for periodic evaluation
- `checkpoint_interval` and `checkpoint_dir` for persistence
- `hidden_sizes`, `activation` (`tanh`, `elu` or `relu`), `shared_trunk` and `init_log_std` for the default MLP policy
- `normalize_observations`, `normalize_rewards`, `clip_observations` and `clip_rewards` for normalisation
- `ppo` for PPO-specific hyperparameters

## Train A Policy

```cpp
#include <hne/hne.hpp>

hne::TrainerConfig config;
config.total_timesteps = 500000;
config.num_envs = 8;
config.checkpoint_dir = "checkpoints";

hne::Trainer trainer(config);
trainer.set_environment_factory([]() {
    return std::make_unique<MyGameEnv>();
});
trainer.add_callback(std::make_shared<hne::ConsoleLogCallback>());

trainer.train();
trainer.export_policy("my_policy.pt");
```

## Continuous Control

Locomotion and other continuous tasks train far better with a few settings that are off by default, which keeps the older discrete examples as they were.

```cpp
config.num_envs = 10;
config.num_threads = 10;             // step the environments on 10 threads
config.normalize_observations = true;
config.normalize_rewards = true;
config.shared_trunk = false;         // the critic gets its own trunk
config.activation = "elu";
config.init_log_std = -0.7f;
config.ppo.mini_batch_size = 2560;
config.ppo.entropy_coeff = 0.0f;
config.ppo.target_kl = 0.03f;
```

With `num_threads` above 1, `VectorizedEnv` splits the environments among that many threads for each step, so an environment has to be safe to step on a thread other than the one that made it, while other instances step at the same time. Instances that share no mutable state, such as one MuJoCo model and data per environment, meet that.

Observation normalisation keeps a running mean and variance of what the environments return, and the policy sees each observation as its distance from the mean in standard deviations, clipped to `clip_observations`. The statistics are saved in checkpoints and in both exports, so inference normalises the same way. Reward normalisation divides rewards by the running deviation of the discounted return, as Stable-Baselines3's `VecNormalize` does, and leaves the episode rewards that callbacks report in the environment's own units.

An episode that ends on a time limit (`truncated` and not `terminated`) has its value bootstrapped from the observation it ended on, which `VectorizedEnv` keeps in `StepResult::final_observation` when it resets the environment. Without that, the critic would learn that the world ends at the time limit.

## Runtime Control

`hne::Trainer` supports both blocking and background execution:

- `train()` runs training synchronously
- `train_async()` runs training on a worker thread
- `pause()`, `resume()`, and `request_stop()` control long-running jobs
- `state()`, `current_iteration()`, `total_timesteps()`, and `latest_metrics()` expose progress

## Evaluation And Persistence

The trainer can:

- run evaluation episodes with `evaluate(...)`
- save and load checkpoints
- export a trained policy for inference use

A checkpoint holds the policy, the critic, Adam's state and the running statistics. `load_checkpoint(path)` before `train()` resumes from it, with the settings of the trainer that loads it, and training goes on until `total_timesteps`, counted from the start of the first run. The environments start new episodes.

```cpp
hne::Trainer trainer(config);
trainer.set_environment_factory(factory);
trainer.load_checkpoint("checkpoints/checkpoint_200.pt");
trainer.train();
```

That split is what makes the training/inference boundary practical: training artifacts are produced once, then loaded by the lighter runtime API.
