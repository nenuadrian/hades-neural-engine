// Checks the Slang GPT-2 of hne_shaders against the GPT-2 124M reference state of llm.c.
//
// llm.c's train_gpt2.py loads the pretrained GPT-2 124M weights into PyTorch, runs one batch in fp32 and writes the
// weights (gpt2_124M.bin) and the batch, logits, loss and parameter gradients (gpt2_124M_debug_state.bin), both in the
// llm.c starter pack. This program compares the forward and backward pass with them, then runs 10 AdamW steps on the
// same batch and compares the losses with the PyTorch values that llm.c's test_gpt2.c expects, using the tolerances
// of that test (1e-2 on logits and losses, 2e-2 on gradients).
//
//     gpt2_check_llmc --data path/to/llmc --device metal --mm coop

#include <hne/shaders/gpt2.hpp>

#include "../common/args.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

using namespace hne::shaders;

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    std::string data = args.str("data", "data/llmc");
    Backend backend = backend_from_string(args.str("device", to_string(default_backend())));
    MatMulKind mm = matmul_kind_from_string(args.str("mm", backend == Backend::Metal ? "coop" : "tiled"));
    std::string dump = args.str("dump", "");  // writes the logits and gradients of step 0 as raw fp32
    args.check_unused();

    LlmcCheckpoint ck = load_llmc_checkpoint(data + "/gpt2_124M.bin");
    const GPT2Config& cfg = ck.cfg;
    size_t n = ck.params.size();
    LlmcDebugState st = load_llmc_debug_state(data + "/gpt2_124M_debug_state.bin", cfg, n);
    std::printf("config V=%u (%u real) T=%u L=%u NH=%u C=%u, %.1fM parameters, batch %u x %u, %s, products %s\n",
                cfg.V, cfg.vocab(), cfg.maxT, cfg.L, cfg.NH, cfg.C, n / 1e6, st.B, st.T, to_string(backend).c_str(),
                to_string(mm).c_str());

    Device dev(backend);
    std::printf("adapter %s\n", dev.adapter_name().c_str());
    GPT2 model(dev, cfg, st.B, st.T, ck.params, mm);
    model.set_batch(st.x, st.y);
    dev.run([&](Encoder& enc) {
        model.forward(enc);
        model.backward(enc);
    });

    bool ok = true;
    size_t BT = size_t{st.B} * st.T;
    std::vector<float> logits = dev.read(model.a["logits"], BT * cfg.V);
    double dmax = 0.0;
    for (size_t i = 0; i < BT; ++i) {
        for (size_t j = 0; j < cfg.vocab(); ++j) {
            dmax = std::max(dmax, std::fabs(double(logits[i * cfg.V + j]) - st.logits[i * cfg.vocab() + j]));
        }
    }
    ok &= dmax < 1e-2;
    std::printf("logits     max abs diff %.2e\n", dmax);
    float loss = model.loss();
    ok &= std::fabs(loss - st.loss) < 1e-2;
    std::printf("loss       slang %.6f   pytorch %.6f   diff %.2e\n", loss, st.loss, std::fabs(loss - st.loss));

    std::vector<float> grads = dev.read(model.g);
    if (!dump.empty()) {
        std::FILE* f = std::fopen(dump.c_str(), "wb");
        std::fwrite(logits.data(), 4, logits.size(), f);
        std::fwrite(grads.data(), 4, grads.size(), f);
        std::fclose(f);
    }
    for (const auto& e : model.layout().entries()) {
        size_t size = e.name == "wte" ? size_t{cfg.vocab()} * cfg.C : e.size;  // llm.c skips the padding rows
        double diff = 0.0, ref = 0.0;
        for (size_t i = 0; i < size; ++i) {
            diff = std::max(diff, std::fabs(double(grads[e.offset + i]) - st.grads[e.offset + i]));
            ref = std::max(ref, std::fabs(double(st.grads[e.offset + i])));
        }
        ok &= diff <= 2e-2;
        std::printf("grad %-9s max abs diff %.2e   max rel diff %.2e\n", e.name.c_str(), diff, diff / (ref + 1e-30));
    }

    // from llm.c test_gpt2.c, produced by PyTorch with AdamW at lr 1e-4, betas (0.9, 0.999), eps 1e-8 and weight
    // decay 0.01
    const float expected[] = {5.270007133483887f, 4.059706687927246f, 3.3751230239868164f, 2.8007826805114746f,
                              2.315382242202759f, 1.8490285873413086f, 1.3946564197540283f, 0.9991465210914612f,
                              0.6240804195404053f, 0.37651097774505615f};
    AdamWParams hp{1e-4, 0.9, 0.999, 1e-8, 0.01};
    dev.run([&](Encoder& enc) { model.adamw(enc, hp); });
    std::vector<float> losses = {loss};
    std::vector<double> times;
    for (int step = 1; step < 10; ++step) {
        auto t0 = std::chrono::steady_clock::now();
        model.train_step(hp);
        losses.push_back(model.loss());
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    for (int step = 0; step < 10; ++step) {
        float d = std::fabs(losses[step] - expected[step]);
        ok &= d < 1e-2f;
        std::printf("step %d  loss slang %.6f   pytorch %.6f   diff %.2e\n", step, losses[step], expected[step], d);
    }
    std::sort(times.begin(), times.end());
    std::printf("median step time %.1f ms\n", times[times.size() / 2]);
    std::printf("overall %s\n", ok ? "OK" : "NOT OK");
    return ok ? 0 : 1;
}
