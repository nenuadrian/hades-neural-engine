# Shader Training

`hne_shaders` trains transformers with compute shaders written in [Slang](https://shader-slang.org), which compiles one
kernel source to Metal on Apple GPUs and to Vulkan and CUDA on NVIDIA GPUs. The library runs the forward pass, the
backward pass and the optimizer of a model as a sequence of kernel dispatches recorded into one command buffer per
step, through [slang-rhi](https://github.com/shader-slang/slang-rhi), the graphics layer that SlangPy uses. It is the
C++ form of a research prototype written in SlangPy, and its kernels are the kernels of that prototype, unchanged.

The library covers GPT-2 as [llm.c](https://github.com/karpathy/llm.c) trains it, the transformer of
[nanochat](https://github.com/karpathy/nanochat), AdamW, and Muon with a set of hierarchical settings. It reads the
token and tokenizer files of llm.c, and the [shader examples](shader-examples.md) build a TinyStories trainer, a step
benchmark and two world-model loops on it.

## Building

`hne_shaders` is off by default and needs no LibTorch.

```bash
cmake -B build -DHNE_BUILD_SHADERS=ON -DHNE_BUILD_EXAMPLES=ON -DHNE_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build -R hne_shaders
```

Configuring fetches slang-rhi at commit `1a97687`, the revision that SlangPy 0.43.1 ships, which downloads the
Slang 2026.12 release for the host (57 MB on macOS, 77 MB on Linux) along with the Vulkan headers and metal-cpp. The
kernels were checked with that compiler, and `HNE_SLANG_RHI_SOURCE_DIR` points the build at a local checkout of
slang-rhi in place of the download. On Linux the Vulkan backend of slang-rhi needs the Xlib headers (`libx11-dev` on Debian and
Ubuntu) at build time. At run time Metal needs macOS on Apple silicon, Vulkan needs the Vulkan loader and
a driver, and CUDA needs the NVIDIA driver and NVRTC from a CUDA toolkit, which slang-rhi loads to compile kernels. On
Windows the build copies the Slang DLLs next to each executable.

The GPU tests pick the default backend of the platform, Metal on Apple and Vulkan elsewhere, and skip themselves when
no device opens. `HNE_SHADERS_TEST_BACKEND=cuda` (or `metal`, `vulkan`) picks another backend, and `none` skips them,
as CI does on its Linux and Windows runners, which have no GPU.

## A Training Step

```cpp
#include <hne/shaders/gpt2.hpp>
#include <hne/shaders/muon.hpp>

using namespace hne::shaders;

Device dev(Backend::Vulkan);
GPT2Config cfg{50304, 256, 6, 6, 384, 50257};  // V (padded), maxT, L, NH, C, V of the softmax
GPT2 model(dev, cfg, 16, 256, gpt2_init(cfg), MatMulKind::Mixed);
auto [groups, ranges] = gpt2_muon_groups(model);  // block matrices for Muon, the rest for AdamW
Muon muon(model, groups);

model.set_batch(x, y);  // 16 x 256 int32 tokens and targets
dev.run([&](Encoder& enc) {
    model.forward(enc);
    model.backward(enc);
    model.adamw(enc, {6e-4, 0.9, 0.95, 1e-8, 0.0}, ranges);
    muon.step(enc);
});
float loss = model.loss();  // waits for the step and reads the mean loss back
```

A step is recorded on the CPU and runs on the GPU after `run` submits it, which lets a loop that reads the loss less
often than once per step keep the GPU busy while the CPU records the next step.

## Headers

| Header | Contents |
| --- | --- |
| `hne/shaders/device.hpp` | `Device` (one GPU and its Slang session), `Buffer` of 4-byte elements, `Encoder`, `Kernel` with arguments bound by name, uploads and reads, and timed encoders that report the GPU time of a submission |
| `hne/shaders/matmul.hpp` | The matrix products behind all layers, with strided and batched operands and causal masks for attention |
| `hne/shaders/gpt2.hpp` | `GPT2` with the parameter layout of llm.c, AdamW, AdamW with one second moment per segment, and readers for llm.c checkpoints and debug states |
| `hne/shaders/muon.hpp` | `Muon` as nanochat runs it, with tiled, periodic and segmented settings |
| `hne/shaders/nanochat.hpp` | `NanoChat`, the transformer of nanochat with nanochat's AdamW groups |
| `hne/shaders/data.hpp` | `Rng` (xoshiro256\*\*), llm.c token files and tokenizers, and top-k sampling |

`GPT2` keeps its embedding and loss virtual, which lets a model with other inputs reuse the blocks, the backward pass
and the optimizers, as the world-model examples do with patches of frames.

## Matrix Products

| Kind | Backends | Arithmetic |
| --- | --- | --- |
| `Tiled` | Metal, Vulkan, CUDA | fp32 on 64 x 64 tiles in workgroup memory |
| `Coop` | Metal | fp32 on 8 x 8 simdgroup matrices, the matrix units of Apple GPUs |
| `Mixed` | Vulkan and CUDA on NVIDIA | bf16 inputs with fp32 accumulation on 16 x 16 x 16 cooperative matrices (tensor cores), with launch plans tuned on an RTX 4090 and a fallback to `Tiled` for calls the plans do not cover |

## Optimizers

`GPT2::adamw` updates the whole parameter buffer or ranges of it, and `adamw_seg` keeps one second moment per segment
of S parameters, which one 32-lane subgroup reduces. `Muon` follows `muon_step_fused` of nanochat (commit `92d63d4`)
in fp32, with Nesterov momentum, MuonEq row equilibration, five Polar Express iterations, the Muon+ renormalization,
NorMuon variance reduction, cautious weight decay and the learning rate scaled by sqrt(max(1, rows / columns)). Its
settings place parts of the step on the levels of the GPU.

| Setting | Effect |
| --- | --- |
| `seg` | NorMuon keeps one second moment per segment of a row, which one subgroup reduces |
| `tile` | Polar Express runs separately on the tiles of a matrix, blocks that one workgroup holds |
| `period` | the steps whose index is a multiple of the period run Polar Express on whole matrices, and 0 keeps all steps on tiles |
| `spectral_tile_scale` | scales the assembled tiled update to unit spectral norm, from a power iteration that carries its vector from one step to the next |

## nanochat

`NanoChat` follows `nanochat/gpt.py` at commit `92d63d4`, with RMSNorm without parameters after the token embedding,
before each block and before the head, rotary embeddings with base 100000 in place of learned positions, QK norm with
gain 1.2, a ReLU² MLP, linear layers without biases, an lm_head untied from the embedding and logits softcapped at 15.
`NanoChat::adamw` holds nanochat's AdamW groups for the embedding and the lm_head, and `muon_groups` hands the block
matrices to `Muon`. The value embeddings, the smear gate, the residual and x0 lambdas, the backout term and the
sliding-window layers of that commit are not implemented yet, and attention spans the full context.

## Checks

The library was checked against references outside it on an Apple M4 Pro (Metal) and on an NVIDIA L40S (CUDA and
Vulkan). The tolerances are those of the reference where it has its own, such as the test of llm.c.

| Check | Reference | Result |
| --- | --- | --- |
| GPT-2 124M, one batch and 10 AdamW steps (`gpt2_check_llmc`) | llm.c debug state from PyTorch in fp32 | passes on Metal (tiled and coop), CUDA and Vulkan (tiled), with a loss of 5.270006 against 5.270009 on Metal and losses within 1.2e-4 over the 10 steps |
| nanochat, one batch and 5 steps of AdamW and Muon (`nanochat_check`) | `examples/nanochat/reference.py`, PyTorch in float64 | gradients within 1e-6 of the largest reference value and losses within 1e-6 on all three backends in fp32 |
| GPT-2 with AdamW and Muon against the SlangPy prototype | the same kernels driven from Python | bit-identical parameters after the steps on Metal in three Muon settings, apart from the token embedding, whose gradient is summed with atomics (differences of 3.7e-9 and below) |
| World model and catch | the SlangPy prototype | bit-identical training steps, game states and plans on Metal |

With the bf16 product, the GPT-2 check moves the loss of the first batch from 5.270 to 5.236 on CUDA and 5.238 on
Vulkan and the losses of the next steps by up to 0.17, outside the fp32 tolerance of the check, as
[GPT-2 against llm.c](shader-examples.md#gpt-2-against-llmc) explains, while the fp32 nanochat reference and the bf16
product agree to within 7.1e-3 on gradients and 8.8e-5 on losses.
