// Checks the nanochat model of hne_shaders against a reference state from reference.py, which PyTorch computes in
// float64. It compares the softcapped logits, the loss and the gradients of one batch, and then the losses of a few
// steps of nanochat's optimizer, AdamW for the embedding and the lm_head and Muon for the block matrices.
//
//   python reference.py --out nanochat_state.bin
//   ./nanochat_check nanochat_state.bin --device metal --mm coop

#include "../common/args.hpp"

#include <hne/shaders/muon.hpp>
#include <hne/shaders/nanochat.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace hne::shaders;

namespace {

double rel_diff(std::span<const float> a, std::span<const float> b) {
    double diff = 0.0, scale = 1e-12;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = std::max(diff, std::abs(static_cast<double>(a[i]) - b[i]));
        scale = std::max(scale, std::abs(static_cast<double>(b[i])));
    }
    return diff / scale;
}

}  // namespace

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    std::string path = args.positional().empty() ? "nanochat_state.bin" : args.positional()[0];
    Backend backend = backend_from_string(args.str("device", to_string(default_backend())));
    MatMulKind mm = matmul_kind_from_string(args.str("mm", backend == Backend::Metal ? "coop" : "tiled"));
    double tol = args.real("tol", 1e-4);
    args.check_unused();

    NanoChatState s = load_nanochat_state(path);
    Device dev(backend);
    std::printf("%s on %s, %zu parameters, B %u T %u\n", path.c_str(), dev.adapter_name().c_str(), s.params.size(),
                s.B, s.T);
    bool ok = true;
    auto report = [&](const char* what, double err, double limit) {
        bool pass = err <= limit;
        ok = ok && pass;
        std::printf("  %-12s %.2e  %s\n", what, err, pass ? "OK" : "NOT OK");
    };

    {
        NanoChat model(dev, s.cfg, s.B, s.T, s.params, mm);
        model.set_batch(s.x, s.y);
        dev.run([&](Encoder& enc) {
            model.forward(enc);
            model.backward(enc);
        });
        uint32_t V = s.cfg.V, Vr = s.cfg.vocab();
        std::vector<float> all = dev.read(model.a["logits"]), logits;
        for (size_t r = 0; r < size_t{s.B} * s.T; ++r) {
            logits.insert(logits.end(), all.begin() + static_cast<std::ptrdiff_t>(r * V),
                          all.begin() + static_cast<std::ptrdiff_t>(r * V + Vr));
        }
        float loss = model.loss();
        std::vector<float> g = dev.read(model.g);
        std::printf("forward and backward, errors relative to the largest reference value\n");
        report("logits", rel_diff(logits, s.logits), tol);
        report("loss", std::abs(loss - s.loss) / s.loss, tol);
        for (const auto& e : model.layout().entries()) {
            auto mine = std::span<const float>(g).subspan(e.offset, e.size);
            auto ref = std::span<const float>(s.grads).subspan(e.offset, e.size);
            report(e.name.c_str(), rel_diff(mine, ref), 10 * tol);
        }
    }

    NanoChat model(dev, s.cfg, s.B, s.T, s.params, mm);
    Muon muon(dev, model.p, model.g, *model.mm_nt, *model.mm_nn, *model.mm_tn, model.muon_groups(), s.muon);
    model.set_batch(s.x, s.y);
    std::printf("%zu steps of AdamW and Muon, loss against the reference\n", s.step_losses.size());
    double worst = 0.0;
    for (size_t step = 0; step < s.step_losses.size(); ++step) {
        dev.run([&](Encoder& enc) {
            model.forward(enc);
            model.backward(enc);
            model.adamw(enc);
            muon.step(enc);
        });
        float loss = model.loss();
        double err = std::abs(loss - s.step_losses[step]) / s.step_losses[step];
        worst = std::max(worst, err);
        std::printf("  step %zu  %.6f  %.6f  %.1e\n", step, loss, s.step_losses[step], err);
    }
    report("steps", worst, 10 * tol);
    std::printf("overall %s\n", ok ? "OK" : "NOT OK");
    return ok ? 0 : 1;
}
