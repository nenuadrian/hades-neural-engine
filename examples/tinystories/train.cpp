// Trains a GPT-2 or a nanochat model on TinyStories with hne_shaders and samples stories from it, a C++ port of
// train_tinystories.py from the shaders research repository. Prepare the data with prepare.py, which writes the token
// files and the tokenizer in the formats of llm.c, then run for example
//
//   tinystories_train --data data/tinystories --device metal --steps 4000
//   tinystories_train --data data/tinystories --model nanochat --device vulkan --steps 4000
//   tinystories_train --data data/tinystories --optim muon --tile 128 --period 0 --tile-scale spectral
//   tinystories_train --data data/tinystories --init runs/<name>.bin --steps 0
//
// The default GPT-2 is the d6 shape of llm.c (6 layers, width 384, 6 heads, the GPT-2 vocabulary padded to 50304),
// about 30M parameters with the tied embedding, trained by AdamW with a peak rate of 1e-3 after 100 warm-up steps and
// cosine decay to a tenth. The nanochat model takes the same shape with its untied head and nanochat's optimizer,
// whose learning rates follow the same schedule as fractions of their peaks. Logs go to <out>/<name>.jsonl, one JSON
// record per line, with the final parameters beside them as raw fp32 in <name>.bin. --init starts from the parameters
// of such a file, and with --steps 0 the run evaluates them and samples a story.

#include "../common/args.hpp"
#include "../common/lm.hpp"

#include <hne/shaders/data.hpp>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>

using namespace hne::shaders;
using json = nlohmann::json;

namespace {

double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Linear warmup, then cosine decay to a tenth of the peak, as lr_at in train_tinystories.py.
double lr_at(int step, int steps, int warmup, double peak) {
    if (step < warmup) return peak * (step + 1) / warmup;
    double frac = static_cast<double>(step - warmup) / std::max(1, steps - warmup);
    return peak * (0.1 + 0.45 * (1.0 + std::cos(std::numbers::pi * frac)));
}

std::string generate(examples::LM& lm, const Tokenizer& tok, const std::string& prompt, int n, uint32_t T, Rng& rng) {
    std::vector<int32_t> ctx{tok.eot()};
    for (int32_t t : tok.encode_greedy(prompt)) ctx.push_back(t);
    for (int i = 0; i < n; ++i) {
        size_t start = ctx.size() > T ? ctx.size() - T : 0;
        std::vector<float> probs = lm.next_probs(std::span<const int32_t>(ctx).subspan(start));
        int32_t next = sample_token(probs, static_cast<uint32_t>(tok.eot()) + 1, rng);
        if (next == tok.eot()) break;
        ctx.push_back(next);
    }
    return tok.decode(std::span<const int32_t>(ctx).subspan(1));
}

}  // namespace

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    std::filesystem::path data = args.str("data", "data/tinystories");
    std::filesystem::path out = args.str("out", "runs");
    Backend backend = backend_from_string(args.str("device", to_string(default_backend())));
    examples::LMOptions o = examples::LMOptions::parse(args, backend);
    int steps = args.integer("steps", 4000);
    int warmup = args.integer("warmup", 100);
    int eval_every = args.integer("eval-every", 250);
    int eval_batches = args.integer("eval-batches", 20);
    int sample_every = args.integer("sample-every", 1000);
    std::string prompt = args.str("prompt", "Once upon a time");
    std::string name = args.str("name", "");
    std::string init = args.str("init", "");
    args.check_unused();

    Device dev(backend);
    examples::LM lm(dev, o);
    if (!init.empty()) {
        std::ifstream f(init, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open " + init);
        std::vector<float> p(static_cast<size_t>(f.tellg()) / sizeof(float));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(p.data()), static_cast<std::streamsize>(p.size() * sizeof(float)));
        lm.load(p);
        if (name.empty()) name = std::filesystem::path(init).stem().string() + "-resumed";
    }
    TokenFile train((data / "TinyStoriesV2_train.bin").string()), val((data / "TinyStoriesV2_val.bin").string());
    Tokenizer tok((data / "gpt2_tokenizer.bin").string());
    std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> vb(static_cast<size_t>(eval_batches));
    for (int k = 0; k < eval_batches; ++k) {
        val.window(static_cast<size_t>(k) * o.B * o.T, o.B, o.T, vb[static_cast<size_t>(k)].first,
                   vb[static_cast<size_t>(k)].second);
    }
    Rng rng(o.seed + 1), srng(o.seed + 2);
    if (name.empty()) name = "tinystories-d" + std::to_string(o.L) + "-cpp-" + to_string(backend) + "-" + o.tag();
    std::filesystem::create_directories(out);
    std::ofstream log(out / (name + ".jsonl"));
    auto record = [&](const json& j) { log << j.dump() << "\n" << std::flush; };
    size_t tokens_per_step = size_t{o.B} * o.T;
    std::printf("%s: %.1fM parameters, %zu tokens per step, %d steps, %.1fM tokens\n", name.c_str(),
                static_cast<double>(lm.n_params()) / 1e6, tokens_per_step, steps,
                static_cast<double>(steps) * static_cast<double>(tokens_per_step) / 1e6);
    record({{"config",
             {{"run", name}, {"model", o.model}, {"backend", to_string(backend)}, {"mm", to_string(o.mm)},
              {"optim", o.optim}, {"L", o.L}, {"NH", o.NH}, {"C", o.C}, {"B", o.B}, {"T", o.T}, {"V", o.V},
              {"steps", steps}, {"lr", o.lr}, {"wd", o.wd}, {"muon_lr", o.muon_lr}, {"warmup", warmup},
              {"seed", o.seed}, {"n_params", lm.n_params()}, {"adapter", dev.adapter_name()}}}});

    std::vector<double> times, encode_times, gpu_times;
    double t_start = now(), vl = 0.0;
    std::vector<int32_t> x, y;
    for (int step = 0; step <= steps; ++step) {
        if (step % eval_every == 0 || step == steps) {
            double sum = 0.0;
            for (auto& [vx, vy] : vb) {
                dev.run([&](Encoder& enc) { lm.eval(enc, vx, vy); });
                sum += lm.loss();
            }
            vl = sum / static_cast<double>(vb.size());
            std::printf("step %5d  val loss %.4f\n", step, vl);
            record({{"step", step}, {"tokens", step * tokens_per_step}, {"val_loss", vl}, {"elapsed", now() - t_start}});
        }
        if ((step > 0 && step % sample_every == 0) || step == steps) {
            std::string text = generate(lm, tok, prompt, 200, o.T, srng);
            std::printf("--- sample at step %d\n%s\n---\n", step, text.c_str());
            record({{"step", step}, {"sample", text}});
        }
        if (step == steps) break;
        train.sample(rng, o.B, o.T, x, y);
        double lr = lr_at(step, steps, warmup, o.lr);
        double t0 = now();
        Encoder enc = dev.timed_encoder();
        lm.step(enc, x, y, lr);
        uint64_t id = dev.submit(enc);
        double t1 = now();
        double gpu = dev.gpu_ms(id);
        float loss = lm.loss();
        double dt = now() - t0;
        if (step >= 5) {
            times.push_back(dt);
            encode_times.push_back(t1 - t0);
            gpu_times.push_back(gpu);
        }
        if (step % 50 == 0) {
            std::printf("step %5d  loss %.4f  lr %.2e  %6.1f ms  (encode %.1f ms, GPU %.1f ms)  %8.0f tok/s\n", step,
                        loss, lr, dt * 1e3, (t1 - t0) * 1e3, gpu, static_cast<double>(tokens_per_step) / dt);
        }
        record({{"step", step}, {"loss", loss}, {"lr", lr}, {"ms", dt * 1e3}, {"encode_ms", (t1 - t0) * 1e3},
                {"gpu_ms", gpu}});
    }

    auto median = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
        return v[v.size() / 2];
    };
    double ms = median(times) * 1e3;
    json summary = {{"name", name},
                    {"steps", steps},
                    {"tokens", steps * tokens_per_step},
                    {"median_ms", ms},
                    {"median_encode_ms", median(encode_times) * 1e3},
                    {"median_gpu_ms", median(gpu_times)},
                    {"tok_per_s", ms > 0 ? static_cast<double>(tokens_per_step) / ms * 1e3 : 0.0},
                    {"wall_s", now() - t_start},
                    {"final_val", vl}};
    record({{"summary", summary}});
    std::printf("%s\n", summary.dump().c_str());
    std::vector<float> p = lm.params();
    std::ofstream(out / (name + ".bin"), std::ios::binary)
        .write(reinterpret_cast<const char*>(p.data()), static_cast<std::streamsize>(p.size() * sizeof(float)));
    return 0;
}
