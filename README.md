# Hades Neural Engine (HNE)

C++20 reinforcement learning library for training and deploying neural network policies in game engines. An example engine making use of HNE is [Hades](https://github.com/nenuadrian/hades-game-engine), a custom C++ game engine built for research and prototyping.

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#building">Build locally</a> ·
  <a href="#architecture">Explore the architecture</a> ·
  <a href="#algorithms">Algorithms</a> ·
  <a href="https://nenuadrian.github.io/hades-neural-engine/">Documentation</a> ·
  <a href="https://nanommo.nenuadrian.com">Used in nanoMMO</a>
</p>

<div align="center">
  <a href="https://github.com/nenuadrian/hades-neural-engine/actions/workflows/build.yml"><img src="https://github.com/nenuadrian/hades-neural-engine/actions/workflows/build.yml/badge.svg" alt="Build and Test"></a>
  <a href="https://github.com/nenuadrian/hades-neural-engine/actions/workflows/docs.yml"><img src="https://github.com/nenuadrian/hades-neural-engine/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
</div>

### Projects using HNE

- [Hades Game Engine](https://github.com/nenuadrian/hades-game-engine/blob/main/examples/spark-duel/README.md)
- [nanoMMO](https://nanommo.nenuadrian.com)
- [Minimum Viable GPT](https://github.com/nenuadrian/mvGPT)

## Architecture

The static libraries below range from light to heavy dependencies, and `hne_shaders` stands apart from LibTorch.

| Library | Dependency | Purpose |
|---------|-----------|---------|
| `hne_core` | nlohmann/json | Types, interfaces (`IEnvironment`, `IAgent`, `SpaceSpec`, `Tensor`), threaded `VectorizedEnv`, `RunningMeanStd`, and `PolicyNet`, which runs an exported policy without LibTorch |
| `hne_training` | hne_core + LibTorch | PPO trainer, MLPPolicy, RolloutBuffer, checkpointing |
| `hne_inference` | hne_core + LibTorch | TorchScript policy loading, single/batched evaluation |
| `hne_imgui` | hne_core + ImGui | Training config editor, metrics dashboard, reward curves |
| `hne_shaders` | hne_core + slang-rhi (fetches Slang) | Transformer training in Slang compute shaders on Metal, Vulkan and CUDA, with GPT-2 as llm.c trains it, the nanochat transformer, AdamW and Muon |

## Quick Start

### CMake Integration

```cmake
# In your project's CMakeLists.txt:
set(HNE_BUILD_TRAINING ON CACHE BOOL "" FORCE)
set(HNE_BUILD_INFERENCE ON CACHE BOOL "" FORCE)
add_subdirectory(hades-neural-engine)

# Editor (training + inference):
target_link_libraries(MyEditor PRIVATE hne_training hne_inference hne_imgui)

# Runtime (inference only):
target_link_libraries(MyRuntime PRIVATE hne_core hne_inference)
```

### Implement an Environment

```cpp
#include <hne/core/environment.hpp>

class MyGameEnv : public hne::IEnvironment {
public:
    hne::SpaceSpec observation_space() const override {
        return hne::BoxSpace{.shape = {8}};
    }
    hne::SpaceSpec action_space() const override {
        return hne::DiscreteSpace{.n = 4};
    }
    hne::Tensor reset(int32_t seed) override { /* ... */ }
    hne::StepResult step(const hne::Action& action) override { /* ... */ }
};
```

### Train a Policy

```cpp
#include <hne/hne.hpp>

hne::TrainerConfig config;
config.total_timesteps = 500000;

hne::Trainer trainer(config);
trainer.set_environment_factory([]() {
    return std::make_unique<MyGameEnv>();
});
trainer.add_callback(std::make_shared<hne::ConsoleLogCallback>());

trainer.train();                           // blocking
trainer.export_policy("my_policy.pt");     // TorchScript export
```

### Run at Runtime

```cpp
#include <hne/inference/runtime.hpp>

hne::InferenceRuntime runtime;
runtime.load("my_policy.pt");

auto agent = runtime.create_agent(entity_id);
auto action = agent->act(observation, /*deterministic=*/true);
```

### Train a Transformer with Shaders

`hne_shaders` trains transformers with compute shaders written in Slang, which run on Apple GPUs through Metal and on
NVIDIA GPUs through Vulkan or CUDA, from the same kernel source. Its examples check GPT-2 against llm.c and the nanochat
model against PyTorch, train both on TinyStories, time a step against llm.c, SlangPy and PyTorch, and run two loops in
which a world model learns inside the frame loop of a game.

```bash
cmake -B build -DHNE_BUILD_SHADERS=ON -DHNE_BUILD_EXAMPLES=ON
cmake --build build
python examples/tinystories/prepare.py --out data/tinystories
build/examples/tinystories_train --data data/tinystories --model nanochat --device metal --steps 4000
```

See [Shader Training](https://nenuadrian.github.io/hades-neural-engine/shaders/) and
[Shader Examples](https://nenuadrian.github.io/hades-neural-engine/shader-examples/) in the documentation.

## Building

Requires LibTorch for training/inference targets. Core library has no LibTorch dependency.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
```

```bash
cmake -B build \
    -DHNE_BUILD_TRAINING=ON \
    -DHNE_BUILD_INFERENCE=ON \
    -DHNE_BUILD_TESTS=ON \
    -DHNE_BUILD_EXAMPLES=ON \
    -DCMAKE_PREFIX_PATH=/path/to/libtorch

cmake --build build
ctest --test-dir build
```

## Documentation

MkDocs Material documentation is configured in this repository and deployed through GitHub Pages from the `main` branch workflow in `.github/workflows/docs.yml`.

To preview it locally:

```bash
python3 -m venv .venv-docs
source .venv-docs/bin/activate
pip install -r requirements-docs.txt
mkdocs serve
```

## Algorithms

- **PPO** (Proximal Policy Optimization) with GAE, clipped surrogate loss, optional KL early stopping

## License

MIT License. See [LICENSE](LICENSE) for details.
