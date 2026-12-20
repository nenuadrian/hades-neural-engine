// Checks the Slang GPT-2 of hne_shaders against the GPT-2 124M reference state of llm.c.
//
// llm.c's train_gpt2.py loads the pretrained GPT-2 124M weights into PyTorch, runs one batch in fp32 and writes the
// weights (gpt2_124M.bin) and the batch, logits, loss and parameter gradients (gpt2_124M_debug_state.bin), both in the
// llm.c starter pack. This program compares the forward pass with them, using the tolerance of llm.c's test_gpt2.c
// (1e-2 on logits and the loss).
//
//     gpt2_check_llmc --data path/to/llmc --device metal --mm coop

#include <hne/shaders/gpt2.hpp>

#include "../common/args.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace hne::shaders;

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    std::string data = args.str("data", "data/llmc");
    Backend backend = backend_from_string(args.str("device", to_string(default_backend())));
    MatMulKind mm = matmul_kind_from_string(args.str("mm", backend == Backend::Metal ? "coop" : "tiled"));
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
    dev.run([&](Encoder& enc) { model.forward(enc); });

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

    std::printf("overall %s\n", ok ? "OK" : "NOT OK");
    return ok ? 0 : 1;
}
