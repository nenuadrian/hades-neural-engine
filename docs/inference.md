# Inference

## Enable Inference

Inference support is compiled behind `HNE_BUILD_INFERENCE` and the `HNE_INFERENCE` define.

```bash
cmake -B build \
    -DHNE_BUILD_INFERENCE=ON \
    -DCMAKE_PREFIX_PATH=/path/to/libtorch
```

## Export From Training

Inference consumes a TorchScript artifact exported by the trainer:

```cpp
trainer.export_policy("my_policy.pt");
```

## Load And Evaluate

```cpp
#include <hne/inference/runtime.hpp>

hne::InferenceRuntime runtime;
runtime.load("my_policy.pt");

auto action = runtime.evaluate(observation, true);
auto batch = runtime.evaluate_batch(observations, true);
```

## Create Runtime Agents

If your engine architecture wants actor-like wrappers, you can create agents directly from the runtime:

```cpp
auto agent = runtime.create_agent(entity_id);
auto action = agent->act(observation, true);
```

## Without LibTorch

`hne::PolicyNet` in `hne_core` evaluates an exported MLP actor in plain C++, which suits a game runtime on platforms where LibTorch isn't available, such as the web through Emscripten and phones. Export the actor as JSON from the trainer.

```cpp
trainer.export_policy_json("my_policy.json");
```

The file holds the spaces, the activation, the observation statistics when the policy was trained on normalised observations, and each layer's weights row by row. Load it once and evaluate it per frame.

```cpp
#include <hne/core/policy_net.hpp>

auto net = hne::PolicyNet::load("my_policy.json");
hne::Action action = net.act(observation);   // the mean, or the largest logit

std::vector<float> out(net.act_size());
net.forward(observation.view(), out);        // the raw outputs
```

`PolicyNet` normalises the observation as training did, then runs the layers with the activation between them. A test checks its outputs against LibTorch's for each activation, with the critic's trunk shared and apart.

## What The Runtime Exposes

- `load(path)` to bring a TorchScript policy into memory, with its activation and observation statistics
- `is_loaded()` to guard runtime code paths
- `evaluate(...)` for single observations
- `evaluate_batch(...)` for batched rollout or simulation code
- `observation_space()` and `action_space()` so the runtime can validate integration assumptions

The inference API is intentionally narrow so it can sit inside gameplay systems without importing training-only concepts.
