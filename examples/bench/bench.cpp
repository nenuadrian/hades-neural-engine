// Times a training step of a GPT-2 or nanochat model in hne_shaders and splits it into the CPU time to record and
// submit the step and the GPU time to run it. A step uploads a batch and records the forward pass, the backward pass
// and the optimizer into one encoder. Three timings come out, each as a median over the timed steps.
//
// - encode, the CPU time to record a step and submit it, which on CUDA includes launching the recorded kernels,
//   since slang-rhi replays a command buffer onto a CUDA stream when it is submitted.
// - GPU, from timestamps at the start and end of the step on Vulkan and CUDA, and from the GPU start and end times of
//   the command buffer on Metal.
// - step, from the start of recording to the loss read back after the GPU has finished, as train_tinystories.py and
//   llm.c time a step, and pipelined, the mean time per step over steps submitted back to back without waiting,
//   which approaches the larger of the encode and GPU times.
//
//   shaders_bench --device vulkan --mm mixed --L 6 --NH 6 --C 384 --B 16 --T 256
//   shaders_bench --model nanochat --device metal --json bench.jsonl

#include "../common/args.hpp"
#include "../common/lm.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>

using namespace hne::shaders;

namespace {

double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    Backend backend = backend_from_string(args.str("device", to_string(default_backend())));
    examples::LMOptions o = examples::LMOptions::parse(args, backend);
    int steps = args.integer("steps", 20);
    int warmup = args.integer("warmup", 3);
    std::string json_path = args.str("json", "");
    std::string label = args.str("label", "");
    args.check_unused();

    Device dev(backend);
    examples::LM lm(dev, o);
    size_t BT = size_t{o.B} * o.T;
    Rng rng(o.seed + 1);
    std::vector<int32_t> x(BT), y(BT);
    for (size_t i = 0; i < BT; ++i) {
        x[i] = static_cast<int32_t>(rng.below(o.Vreal));
        y[i] = static_cast<int32_t>(rng.below(o.Vreal));
    }
    const double lr = o.lr;
    std::printf("%s %s on %s, %.1fM parameters, B %u T %u\n", o.model.c_str(), o.tag().c_str(),
                dev.adapter_name().c_str(), static_cast<double>(lm.n_params()) / 1e6, o.B, o.T);

    double t0 = now();
    for (int i = 0; i < warmup; ++i) {
        dev.run([&](Encoder& enc) { lm.step(enc, x, y, lr); });
        (void)lm.loss();
    }
    std::printf("  warm-up of %d steps, with kernel compilation, %.1f s\n", warmup, now() - t0);

    std::vector<double> encode, gpu, step;
    float loss = 0.0f;
    for (int i = 0; i < steps; ++i) {
        double a = now();
        Encoder enc = dev.timed_encoder();
        lm.step(enc, x, y, lr);
        uint64_t id = dev.submit(enc);
        double b = now();
        gpu.push_back(dev.gpu_ms(id));
        loss = lm.loss();
        step.push_back((now() - a) * 1e3);
        encode.push_back((b - a) * 1e3);
    }

    dev.wait();
    double p0 = now();
    for (int i = 0; i < steps; ++i) dev.run([&](Encoder& enc) { lm.step(enc, x, y, lr); });
    loss = lm.loss();
    double pipelined = (now() - p0) * 1e3 / steps;

    double m_encode = median(encode), m_gpu = median(gpu), m_step = median(step);
    std::printf("  encode    %8.2f ms  (record and submit, CPU)\n", m_encode);
    std::printf("  GPU       %8.2f ms\n", m_gpu);
    std::printf("  step      %8.2f ms  %9.0f tok/s  (recorded, run and loss read back)\n", m_step,
                static_cast<double>(BT) / m_step * 1e3);
    std::printf("  pipelined %8.2f ms  %9.0f tok/s  (%d steps back to back)\n", pipelined,
                static_cast<double>(BT) / pipelined * 1e3, steps);
    std::printf("  loss after %d steps on one batch %.4f\n", warmup + 2 * steps, loss);

    if (!json_path.empty()) {
        nlohmann::json j = {{"label", label},
                            {"model", o.model},
                            {"tag", o.tag()},
                            {"backend", to_string(backend)},
                            {"adapter", dev.adapter_name()},
                            {"L", o.L},
                            {"NH", o.NH},
                            {"C", o.C},
                            {"V", o.V},
                            {"B", o.B},
                            {"T", o.T},
                            {"n_params", lm.n_params()},
                            {"steps", steps},
                            {"encode_ms", m_encode},
                            {"gpu_ms", m_gpu},
                            {"step_ms", m_step},
                            {"pipelined_ms", pipelined},
                            {"tok_per_s", static_cast<double>(BT) / m_step * 1e3},
                            {"pipelined_tok_per_s", static_cast<double>(BT) / pipelined * 1e3}};
        std::ofstream(json_path, std::ios::app) << j.dump() << "\n";
    }
    return 0;
}
