# Shader Examples

The examples of `hne_shaders` build with `HNE_BUILD_SHADERS=ON` and `HNE_BUILD_EXAMPLES=ON`, and the programs land in
`build/examples`. All of them take `--device metal`, `vulkan` or `cuda` (Metal on Apple and Vulkan elsewhere by
default) and `--mm tiled`, `coop` or `mixed` for the matrix product.

| Program | Source | Purpose |
| --- | --- | --- |
| `gpt2_check_llmc` | `examples/gpt2/check_llmc.cpp` | checks GPT-2 124M against the reference state of llm.c |
| `nanochat_check` | `examples/nanochat/check.cpp`, `reference.py` | checks the nanochat model and its optimizer against PyTorch in float64 |
| `tinystories_train` | `examples/tinystories/train.cpp`, `prepare.py` | trains GPT-2 or nanochat on TinyStories and samples stories |
| `shaders_bench` | `examples/bench/bench.cpp` | times a training step and splits it into CPU encoding and GPU time |
| `matmul_bench` | `examples/matmul/bench.cpp`, `naive.slang` | times the matrix products on two square matrices and checks them against the CPU |
| `worldmodel_loop` | `examples/worldmodel/loop.cpp` | a transformer that learns to predict the frames of a particle world inside the frame loop |
| `catch_agent` | `examples/catch/catch.cpp` | an agent that learns a world model of a catch game while it plays and plans with it |

## GPT-2 Against llm.c

llm.c ships a reference for GPT-2 124M, which PyTorch writes in fp32 from the pretrained weights, with one batch and
its logits, loss and parameter gradients. `gpt2_check_llmc` loads the weights, compares the forward and backward pass
with the reference, runs 10 AdamW steps on the batch and compares the losses with the values that the test of llm.c
expects, at the tolerances of that test. The two files come from the Hugging Face dataset `karpathy/llmc-starter-pack`,
which `dev/download_starter_pack.sh` of llm.c also fetches, `gpt2_124M.bin` (497,904,640 bytes) and
`gpt2_124M_debug_state.bin` (549,369,860 bytes).

```bash
build/examples/gpt2_check_llmc --data path/to/llmc --device metal --mm coop
```

On the M4 Pro the check passes with both fp32 products, with a loss of 5.270006 against 5.270009 in the reference,
logits within 9.9e-4 and the losses of the 10 steps within 1.2e-4 of those of the CPU test of llm.c, and on the L40S it
passes through CUDA and Vulkan with the tiled product. The bf16 product fails it, as the next paragraph
describes.

With the bf16 product the loss of the batch comes out at 5.236 on CUDA and 5.238 on Vulkan against 5.270, and the
losses of steps 1 to 4 differ from the reference by 0.076 to 0.172 before they come back to within 0.003 at step 9.
The SlangPy prototype gives the same first two losses on the same GPU, 5.236270 and 3.888103 on CUDA, which places the
difference in the bf16 arithmetic that the two share. llm.c's own bf16 build, checked by its test against the same
reference, moves the loss of the batch by 0.012 (5.257914 against 5.270009) and the losses of its 10 steps, which run
with gradient clipping and a second-moment decay of 0.95, by 0.022 at most. The bf16 product of `hne_shaders` therefore
strays further from fp32 on this batch than llm.c does, for a reason not yet found. In training on TinyStories it ends at a
validation loss of 1.747, against 1.748 for the fp32 tiled product of the prototype with the same settings.

## nanochat

`reference.py` builds the nanochat model of `hne_shaders` in PyTorch in float64 and writes a reference state with the
logits, loss and gradients of one batch, followed by the losses of five steps of nanochat's optimizer, AdamW for the
embedding and the lm_head and Muon for the block matrices. Its optimizer steps copy `adamw_step_fused` and
`muon_step_fused` of `nanochat/optim.py` line for line, and the weights start from nanochat's `init_weights`, with
small random values in the two projections that nanochat starts at zero so that all matrices receive gradients.

```bash
pip install torch numpy
python examples/nanochat/reference.py --out nanochat_state.bin
build/examples/nanochat_check nanochat_state.bin --device vulkan --mm tiled
```

| Backend, product | Logits | Gradients | Losses over 5 steps |
| --- | --- | --- | --- |
| Metal, coop and tiled | 1.4e-5 | 6.7e-7 to 9.6e-7 | 8.1e-7 |
| CUDA, tiled | 4.0e-7 | 6.5e-7 to 9.0e-7 | 9.3e-7 |
| Vulkan, tiled | 4.0e-7 | 6.3e-7 to 9.3e-7 | 7.0e-7 |
| CUDA, bf16 mixed | 2.3e-3 | 3.6e-3 to 7.1e-3 | 8.8e-5 |
| Vulkan, bf16 mixed | 2.4e-3 | 3.6e-3 to 7.1e-3 | 8.1e-5 |

The errors are relative to the largest value of the reference tensor, and `--tol` sets the tolerance, 1e-4 by default
(the bf16 rows ran with 2e-2).

## TinyStories

`prepare.py` downloads TinyStories (the GPT-4 stories of version 2 from the Hugging Face dataset
`roneneldan/TinyStories`, the validation text of 22.5 MB and the first 600 MB of the training text) and writes the
token files of llm.c with the GPT-2 tokenizer, about 140M training tokens, along with `gpt2_tokenizer.bin` in the
format of llm.c. `tinystories_train` then trains a model and samples stories from it.

```bash
pip install numpy tiktoken
python examples/tinystories/prepare.py --out data/tinystories
build/examples/tinystories_train --data data/tinystories --device metal --steps 4000
build/examples/tinystories_train --data data/tinystories --model nanochat --device vulkan --mm mixed --steps 10000
build/examples/tinystories_train --data data/tinystories --optim muon --tile 128 --period 0 --tile-scale spectral
```

The default GPT-2 is the d6 shape of llm.c (6 layers, width 384, 6 heads and the GPT-2 vocabulary padded to 50304),
about 30M parameters with the tied embedding, and it trains with AdamW at a peak rate of 1e-3 after 100 warm-up steps
with cosine decay to a tenth. `--optim muon` hands the block matrices to Muon, with `--tile`, `--period`, `--seg` and
`--tile-scale` for its hierarchical settings and `--adam-seg` for segmented AdamW. `--model nanochat` trains the
nanochat model of the same shape, 49M parameters with its untied head, with nanochat's optimizer, whose learning rates
follow the same schedule as fractions of their peaks. The log goes to `runs/<name>.jsonl` with one JSON record per
line, the final parameters to `runs/<name>.bin`, and the prompt for the samples is "Once upon a time".
`--init runs/<name>.bin` starts from the parameters of an earlier run of the same model, and with `--steps 0` it
evaluates them and samples a story without training.

On the L40S through Vulkan with the bf16 product, 10,000 steps at batch 16 x 256 (41M tokens), with a peak rate of
6e-4, 100 warm-up steps, cosine decay to a tenth and no weight decay, gave the validation losses below. The SlangPy
row is the Python trainer of the research prototype with the same settings and data, and the llm.c row is
`train_gpt2cu` in bf16 at commit `f1e2ace` with the same schedule and its gradient clipping switched off, which
evaluates on its own validation batches. All three evaluate 20 batches once per 500 steps, and the wall times include
evaluation and samples.

| Run | Parameters | 1,000 | 2,500 | 5,000 | 7,500 | 10,000 | Median step | Wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-2, `tinystories_train` | 30.1M | 2.666 | 2.216 | 1.945 | 1.809 | 1.747 | 26.3 ms | 279 s |
| GPT-2, SlangPy | 30.1M | 2.655 | 2.211 | 1.950 | 1.806 | 1.748 | 31.5 ms | 442 s |
| GPT-2, llm.c bf16 | 30.4M | 2.685 | 2.228 | 1.967 | 1.821 | 1.761 | 10.0 ms | 103 s |
| nanochat, `tinystories_train` | 49.3M | 2.251 | 1.985 | 1.797 | 1.676 | 1.622 | 33.4 ms | 349 s |

The C++ trainer and the prototype follow the same curve, and the C++ one needs 63% of the wall time, with 52 s of
the 163 s saved coming from its shorter step and the rest from evaluation, sampling and start-up. The nanochat model,
with nanochat's optimizer and 64% more parameters from its untied head, ends 0.125 below the GPT-2 of the same shape,
and at step 10,000 it continues the prompt as follows.

> Once upon a time, in a bright sunny day, there was a little girl named Sally. Sally was very excited because she had
> a new notebook. She could not wait to get her notebook and draw pictures of her family.

## Matrix Products

`matmul_bench` multiplies two square matrices of random numbers with the products named in `--kinds`, takes the median
GPU time of 10 runs after a warm-up run, and compares 256 elements of the result with a product in double precision on
the CPU. The naive kernel in `examples/matmul/naive.slang` gives each element of the result to one thread, which reads
a row of A and a column of B from device memory, while the tiled product stages tiles of both in workgroup memory and
the coop product runs on 8 x 8 cooperative matrices.

```bash
build/examples/matmul_bench --device metal --n 2048 --kinds naive,tiled,coop
```

The error is the largest difference from the CPU over the 256 elements, divided by their root mean square. On the
Apple M4 Pro at n = 2048 the tiled product ran 3.8 times as fast as the naive kernel, and the coop product 2.4 times as
fast as the tiled one.

| Product | Time | GFLOP/s | Error |
| --- | --- | --- | --- |
| naive | 31.2 ms | 551 | 3.6e-6 |
| tiled | 8.21 ms | 2,094 | 3.6e-6 |
| coop | 3.48 ms | 4,939 | 3.6e-6 |

## Benchmark

`shaders_bench` builds a model, runs a few warm-up steps, which compile the kernels, and then times 20 steps of
uploading a batch, recording the forward pass, the backward pass and the optimizer into one encoder and submitting it.
It reports the medians of four times.

| Time | Meaning |
| --- | --- |
| encode | the CPU time to record and submit a step, which on CUDA includes launching the recorded kernels, since slang-rhi replays a command buffer onto a CUDA stream when it is submitted |
| GPU | the time between timestamps at the start and end of the step on Vulkan and CUDA, and between the GPU start and end times of the command buffer on Metal |
| step | from the start of recording to the loss read back after the GPU has finished, as llm.c and the Python trainer time a step |
| pipelined | the mean time per step over 20 steps submitted back to back without waiting, which approaches the larger of the encode and GPU times |

```bash
build/examples/shaders_bench --device vulkan --mm mixed --L 6 --NH 6 --C 384 --B 16 --T 256
build/examples/shaders_bench --model nanochat --device metal --json bench.jsonl
```

The benchmark ran the final build on both machines. The SlangPy rows come from `bench_step.py` of the research
prototype, which drives the same kernels from Python and times the same four quantities, with the upload of the batch
inside the encode time in both. GPT-2 d6 has 30.1M parameters at batch 16 x 256, GPT-2 124M runs at batch 8 x 256,
nanochat d6 has 49.3M parameters at batch 16 x 256, and the smallest GPT-2 has 0.4M parameters (2 layers, width 128,
vocabulary 256) at batch 4 x 64. Times are in ms per step.

### Apple M4 Pro

The Mac rows give the range over two runs, and SlangPy reads no GPU timestamps on Metal. The PyTorch rows are the
median step of the same GPT-2 in PyTorch 2.16.0 on MPS in eager mode, synchronized after each step, from
`compare_pytorch.py` of the prototype. `examples/bench/pytorch_step.py` times the same GPT-2 d6 step in PyTorch
outside the prototype, with GPT-2 initialization and AdamW on one batch of random tokens, and in a later session it
gave a median step of 224.6 ms on MPS, while `shaders_bench` with the coop product took 260.8 ms.

| Model | Product | Implementation | Encode | GPU | Step | Pipelined |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 d6 | coop | C++ | 1.7 to 1.8 | 255 to 258 | 257 to 263 | 255 to 263 |
| GPT-2 d6 | coop | SlangPy | 3.5 | | 261 to 263 | 256 to 262 |
| GPT-2 d6 | fp32 | PyTorch | | | 235 | |
| GPT-2 d6 | tiled | C++ | 1.7 to 1.9 | 436 to 437 | 440 to 441 | 434 to 440 |
| GPT-2 d6 | tiled | SlangPy | 3.6 | | 442 to 443 | 435 |
| GPT-2 124M | coop | C++ | 3.6 | 426 to 452 | 431 to 459 | 427 to 461 |
| GPT-2 124M | coop | SlangPy | 6.7 | | 446 to 464 | 444 to 464 |
| GPT-2 124M | fp32 | PyTorch | | | 418 | |
| nanochat d6 | coop | C++ | 2.3 | 288 to 290 | 291 to 294 | 289 to 295 |
| GPT-2 0.4M | coop | C++ | 0.6 | 1.8 to 2.0 | 2.6 to 2.9 | 1.4 to 1.7 |
| GPT-2 0.4M | coop | SlangPy | 1.3 | | 4.0 to 4.2 | 1.7 to 1.8 |
| GPT-2 0.4M | fp32 | PyTorch | | | 1.9 | |
| GPT-2 0.4M | tiled | C++ | 1.8 to 1.9 | 4.0 | 6.9 to 7.3 | 2.7 |
| GPT-2 0.4M | tiled | SlangPy | 1.2 | | 4.2 to 4.4 | 2.9 |

On the Mac the GPU sets the pace at the d6 and 124M shapes, where the steps of the C++ library and of SlangPy differ by
less than the spread between runs, and PyTorch on MPS takes 8% to 11% less time per step than the C++ library at d6
and 3% to 10% less at 124M. At the smallest shape the C++ library takes 2.6 to 2.9 ms per synchronized step with the
coop product, against 4.0 to 4.2 ms for SlangPy and 1.9 ms for PyTorch, and 1.4 to 1.7 ms when its steps are
pipelined. The encode times at that shape vary between identical runs, from 0.6 to 2.9 ms for coop across runs of 100 and
300 steps, while the pipelined time stays between 1.3 and 1.7 ms, which shows that on the Mac a step recorded after a wait
for the GPU includes the CPU core coming back up to speed, and there the pipelined time is the better bound on the CPU
cost of a step.

### NVIDIA L40S

The L40S rows come from one run each with driver 595.112.07, apart from GPT-2 d6 with the bf16 product, which ran four times, with all times agreeing to within 0.15 ms apart from the pipelined times of SlangPy. The llm.c rows give the median of steps 10 to 300 of
`train_gpt2cu` on TinyStories as llm.c reports them, which time the step through the loss read back, for its fp32
build with TF32 off (`-f 0`) and its bf16 build.

| Model | Product | Implementation | Encode | GPU | Step | Pipelined |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 d6 | tiled | C++, CUDA | 1.04 | 67.9 | 68.4 | 68.2 |
| GPT-2 d6 | tiled | SlangPy, CUDA | 6.32 | 67.3 | 73.0 | 68.3 |
| GPT-2 d6 | tiled | C++, Vulkan | 0.88 | 84.7 | 86.3 | 84.7 |
| GPT-2 d6 | tiled | SlangPy, Vulkan | 6.61 | 84.5 | 92.0 | 85.0 |
| GPT-2 d6 | fp32 | llm.c | | | 40.0 | |
| GPT-2 d6 | bf16 | C++, CUDA | 0.85 | 29.2 | 29.6 | 29.3 |
| GPT-2 d6 | bf16 | SlangPy, CUDA | 7.59 | 28.7 | 35.9 | 344 to 348 |
| GPT-2 d6 | bf16 | C++, Vulkan | 0.90 | 24.3 | 25.9 | 24.5 |
| GPT-2 d6 | bf16 | SlangPy, Vulkan | 6.51 | 24.2 | 31.5 | 28 to 196 |
| GPT-2 d6 | bf16 | llm.c | | | 10.1 | |
| GPT-2 124M | tiled | C++, CUDA | 2.02 | 122.7 | 123.6 | 123.5 |
| GPT-2 124M | tiled | SlangPy, CUDA | 12.07 | 121.5 | 132.4 | 123.3 |
| GPT-2 124M | tiled | C++, Vulkan | 1.65 | 132.6 | 134.9 | 132.8 |
| GPT-2 124M | tiled | SlangPy, Vulkan | 12.32 | 132.1 | 145.2 | 133.0 |
| GPT-2 124M | fp32 | llm.c | | | 81.8 | |
| GPT-2 124M | bf16 | C++, CUDA | 1.58 | 48.5 | 49.4 | 49.0 |
| GPT-2 124M | bf16 | SlangPy, CUDA | 14.80 | 47.4 | 61.5 | 49.2 |
| GPT-2 124M | bf16 | C++, Vulkan | 1.72 | 39.1 | 41.5 | 39.8 |
| GPT-2 124M | bf16 | SlangPy, Vulkan | 12.45 | 38.3 | 51.6 | 40.2 |
| GPT-2 124M | bf16 | llm.c | | | 21.4 | |
| nanochat d6 | tiled | C++, CUDA | 1.47 | 85.5 | 86.0 | 85.6 |
| nanochat d6 | tiled | C++, Vulkan | 1.16 | 108.8 | 110.7 | 108.9 |
| nanochat d6 | bf16 | C++, CUDA | 1.06 | 37.5 | 38.0 | 37.6 |
| nanochat d6 | bf16 | C++, Vulkan | 1.21 | 31.3 | 33.2 | 31.4 |

On the L40S the C++ library records and submits a step in 0.85 to 2.0 ms, six to nine times less CPU time than SlangPy
at the same shapes, which brings its synchronized step to within 0.4 to 2.4 ms of the GPU time, against 5.7 to 14.1 ms
for SlangPy. The GPU times of the two match, since they run the same kernels, and pipelined steps reach the GPU time in both,
apart from SlangPy at d6 with the bf16 product, whose pipelined steps took 344 to 348 ms on CUDA and 28 to 196 ms on
Vulkan over four runs, a fault of the prototype that is not yet traced. The steps of llm.c
remain shorter, by 1.7 times at d6 and 1.5 times at 124M in fp32 against the CUDA tiled product, and by 2.6 times at
d6 and 1.9 times at 124M in bf16 against the Vulkan bf16 product, the faster of the two bf16 paths here.

At the smallest GPT-2, timed over 100 steps, the CPU sets the pace for SlangPy, whose pipelined steps take as long as
its encoding.

| Product | Implementation | Encode | GPU | Step | Pipelined |
| --- | --- | --- | --- | --- | --- |
| tiled | C++, CUDA | 0.39 | 1.37 | 1.53 | 1.39 |
| tiled | SlangPy, CUDA | 2.31 | 1.37 | 3.47 | 2.29 |
| tiled | C++, Vulkan | 0.34 | 1.78 | 2.51 | 1.80 |
| tiled | SlangPy, Vulkan | 2.52 | 1.77 | 4.80 | 2.36 |
| bf16 | C++, CUDA | 0.31 | 0.52 | 0.68 | 0.52 |
| bf16 | SlangPy, CUDA | 2.86 | 0.51 | 3.24 | 2.82 |
| bf16 | C++, Vulkan | 0.34 | 1.54 | 2.32 | 1.18 |
| bf16 | SlangPy, Vulkan | 2.61 | 1.62 | 4.81 | 2.44 |

Pipelined C++ steps take 0.52 to 1.80 ms there against 2.29 to 2.82 ms, which gives 1.3 to 5.4 times as many steps
per second, with the largest gap on CUDA with the bf16 product, where a step runs on the GPU in half a millisecond.

## World Model

`worldmodel_loop` runs a world of balls under gravity with elastic walls, in which gravity flips sign at the frames
given by `--switch`. Each frame encodes one command buffer that steps the world, renders it into a ring buffer of
recent frames, gathers a batch of windows from that buffer and runs one training step of the model. The model is the
GPT-2 of `hne_shaders` with frames for tokens, 8 x 8 pixel patches in a window of frames, where the token of a patch
predicts the same patch one frame later and the loss is the mean squared error over pixels. The loss of the newest
window, computed before the update, is the live prediction error.

```bash
build/examples/worldmodel_loop check
build/examples/worldmodel_loop run --frames 6000 --switch 2000,4000 --out runs
```

`check` compares the loss with the CPU and checks that the gradients are finite, and its dump matches the SlangPy
prototype bit for bit on Metal, from the frames to the gradients. Over 1,500 frames on the M4 Pro, a frame with
prediction and one training step took 13.8 ms (median) in the C++ port and in the prototype, with 15.4 ms and 15.6 ms
at the 99th percentile, while prediction alone took 4.9 ms and 5.0 ms. In the prototype the error on the new gravity
fell from 1.07 to 0.82 of the copy baseline within 100 frames of a switch, and back on the first gravity the model
passed its earlier best within 200 frames, which suggests that part of what it knew survived the second regime.

## Catch

`catch_agent` plays catch, a ball that falls on a 32 x 32 grid and a paddle with three actions. Each frame steps the
game with the action chosen in the frame before, renders the frame, trains a world model on a batch of windows from
recent frames, rolls candidate plans of a few actions through the model and picks the next action, all as kernels in
one command buffer, and the loop reads back from the GPU once per 254 frames apart from its probes. The rules change at
the frames given by `--switch`, by swapping the left and right controls or by adding a side wind, and the model has to
learn the new rules from play. `--policy` picks the planner (`model`), the true game (`oracle`), a rule that moves the
paddle towards the ball (`heuristic`) or random actions.

```bash
build/examples/catch_agent check
build/examples/catch_agent run --policy model --frames 12000 --switch 3000,6000,9000 --out runs
```

`check` matches the SlangPy prototype bit for bit on Metal, from the game state to the gradients and the chosen plan.
Over 12,000 frames with the controls swapped at frames 3,000, 6,000 and 9,000, the planning agent of the C++ port
caught 96%, 86%, 84% and 87% of the balls in the four periods with seed 0 on the M4 Pro, against means of 98%, 86%,
87% and 85% over three seeds of the prototype. It got back to 9 catches in 10 after 289 frames from the start and
after 740 to 901 frames from a swap, while the heuristic, which cannot learn, caught 21% and 17% of the balls with
swapped controls. The oracle and heuristic agents give the same catches and recovery times in both ports, and over
2,000 frames the C++ port recorded a frame in 5.7 ms (median) against 7.3 ms for the prototype.
