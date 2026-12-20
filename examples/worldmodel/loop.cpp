// The world-model loop, where a transformer learns to predict the frames of a particle world inside the frame loop.
//
// Each frame encodes one command buffer that steps the world, renders it into a ring buffer of recent frames, gathers
// a batch of windows from that buffer and runs one training step of the model, all as Slang kernels on one device.
// Row 0 of the batch is the newest window, whose loss, computed before the update, is the live prediction error. The
// world is balls under gravity with elastic walls, and the gravity flips sign at the frames given by --switch.
//
// The model is the GPT-2 of hne_shaders with frames for tokens. A window of K frames is K * 64 tokens of 8 x 8
// pixels, the token of patch p in frame f predicts patch p of frame f + 1, and the causal attention lets it see the
// earlier frames whole and its own frame up to patch p. One 64 x C matrix (wte, tied as in GPT-2) projects patches in
// and features out, learned positions cover the window, and the loss is the mean squared error over pixels. This is
// a port of worldmodel/loop.py of the shaders project.
//
//     worldmodel_loop check [--dump file]
//     worldmodel_loop run --frames 6000 --switch 2000,4000 --out runs

#include <hne/shaders/data.hpp>
#include <hne/shaders/gpt2.hpp>

#include "../common/args.hpp"
#include "common.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>

using namespace hne::shaders;
using nlohmann::json;

namespace {

constexpr uint32_t P = 64;  // values per patch token
constexpr uint32_t FRAME = 64 * 64;
const char* const kWorldKernels[] = {"sim_step", "render", "gather", "add_positions", "positions_backward",
                                     "mse_forward", "mse_backward"};

// GPT-2 blocks with patch tokens in and patch predictions out, trained with a mean squared error.
class FrameModel : public GPT2 {
public:
    FrameModel(Device& dev, const GPT2Config& cfg, uint32_t B, uint32_t T, std::span<const float> params,
               MatMulKind mm)
        : GPT2(dev, cfg, B, T, params, mm) {
        if (cfg.V != P) throw std::invalid_argument("FrameModel needs V = 64, the values of a patch");
        for (const char* name : kWorldKernels) w_[name] = dev.kernel("world", name);
        uint32_t BT = B * T;
        inp = dev.buffer(BT * P);
        target = dev.buffer(BT * P);
        copy_losses = dev.buffer(BT);
    }

    void wk(Encoder& enc, const char* name, uint32_t threads, std::initializer_list<Arg> args) {
        w_.at(name).dispatch(enc, threads, args);
    }

    void embed_forward(Encoder& enc) override {
        uint32_t C = cfg_.C, BT = B_ * T_;
        (*mm_nn)(enc, inp, p, a["encoded"], BT, C, P, {P, 1}, {C, 1}, {.offs = {0, po("wte"), 0}});
        wk(enc, "add_positions", BT * C,
           {{"x", a["encoded"]}, {"p", p}, {"wpeOff", po("wpe")}, {"BT", BT}, {"T", T_}, {"C", C}});
    }

    void loss_forward(Encoder& enc) override {
        uint32_t BT = B_ * T_;
        wk(enc, "mse_forward", BT,
           {{"losses", a["losses"]}, {"pred", a["logits"]}, {"target", target}, {"rows", BT}, {"P", P}});
        // the error of predicting the patches unchanged, as a baseline
        wk(enc, "mse_forward", BT,
           {{"losses", copy_losses}, {"pred", inp}, {"target", target}, {"rows", BT}, {"P", P}});
    }

    void loss_backward(Encoder& enc) override {
        uint32_t BT = B_ * T_;
        wk(enc, "mse_backward", BT * P,
           {{"dpred", d["logits"]}, {"pred", a["logits"]}, {"target", target}, {"n", BT * P},
            {"scale", 2.0f / static_cast<float>(P * BT)}});
    }

    void embed_backward(Encoder& enc) override {
        uint32_t C = cfg_.C, BT = B_ * T_;
        (*mm_tn)(enc, inp, d["x"], g, P, C, BT, {1, P}, {C, 1}, {.beta = 1.0f, .offs = {0, 0, po("wte")}});
        wk(enc, "positions_backward", T_ * C,
           {{"g", g}, {"dout", d["x"]}, {"wpeOff", po("wpe")}, {"B", B_}, {"T", T_}, {"C", C}});
    }

    void gather(Encoder& enc, const Buffer& ring, uint32_t R, const Buffer& starts, uint32_t K) {
        wk(enc, "gather", B_ * K * FRAME,
           {{"inp", inp}, {"target", target}, {"ring", ring}, {"starts", starts}, {"R", R}, {"B", B_}, {"K", K}});
    }

    Buffer inp, target, copy_losses;

private:
    std::map<std::string, Kernel> w_;
};

// Balls under gravity with elastic walls, stepped and rendered by Slang kernels into a ring buffer of R frames.
class World {
public:
    World(FrameModel& model, uint32_t n, float radius, uint32_t ring_frames, uint64_t seed, float vmax = 3.0f)
        : R(ring_frames), m_(model), n_(n), radius_(radius), vmax_(vmax) {
        Rng rng(seed);
        std::vector<float> pos(2 * n), vel(2 * n), state(4 * n);
        for (auto& x : pos) x = static_cast<float>((radius + 1) + (64 - 2 * radius - 2) * rng.uniform());
        for (auto& x : vel) x = static_cast<float>(-1.5 + 3.0 * rng.uniform());
        for (uint32_t i = 0; i < n; ++i) {
            state[4 * i] = pos[2 * i];
            state[4 * i + 1] = pos[2 * i + 1];
            state[4 * i + 2] = vel[2 * i];
            state[4 * i + 3] = vel[2 * i + 1];
        }
        balls = model.device().buffer(std::span<const float>(state));
        ring = model.device().buffer(size_t{R} * FRAME);
    }

    void encode_step(Encoder& enc, float gx, float gy) {
        m_.wk(enc, "sim_step", n_,
              {{"balls", balls}, {"n", n_}, {"gx", gx}, {"gy", gy}, {"radius", radius_}, {"vmax", vmax_}});
        m_.wk(enc, "render", FRAME,
              {{"ring", ring}, {"frameOff", (t % R) * FRAME}, {"balls", balls}, {"n", n_}, {"radius", radius_}});
        ++t;
    }

    uint32_t R;
    Buffer balls, ring;
    uint32_t t = 0;  // frames rendered so far

private:
    FrameModel& m_;
    uint32_t n_;
    float radius_, vmax_;
};

// Frames of the ring as 64 x 64 images, with the patch-major layout undone.
std::vector<float> read_frames(Device& dev, const World& world, uint32_t first, uint32_t count) {
    std::vector<float> ring = dev.read(world.ring), img(size_t{count} * FRAME);
    for (uint32_t i = 0; i < count; ++i) {
        const float* f = &ring[size_t((first + i) % world.R) * FRAME];
        for (uint32_t p = 0; p < 64; ++p) {
            for (uint32_t q = 0; q < 64; ++q) {
                img[size_t{i} * FRAME + ((p / 8) * 8 + q / 8) * 64 + (p % 8) * 8 + q % 8] = f[p * 64 + q];
            }
        }
    }
    return img;
}

struct Options {
    bool save_frames;
    std::string what, device, mm, mode, switches, name, out, dump;
    int frames, freeze_at, K, B, L, NH, C, warmup, balls, R, probe_every, seed;
    double lr, radius, g;
};

// One training step of the frame model on rendered frames, whose loss is compared with the mean squared error of the
// predictions read back. --dump writes the parameters, the frames and the results, which loop.py can replay and
// compare bit for bit. The format is in common.hpp.
int check(const Options& o) {
    Device dev(backend_from_string(o.device), {WORLDMODEL_DIR});
    uint32_t K = 2, B = 2, T = K * 64;
    GPT2Config cfg{P, T, 2, 2, 64, 0};
    std::vector<float> params = gpt2_init(cfg, 1);
    FrameModel model(dev, cfg, B, T, params, matmul_kind_from_string(o.mm));
    World world(model, 6, 4.0f, 16, 3);
    dev.run([&](Encoder& enc) {
        for (int i = 0; i < 8; ++i) world.encode_step(enc, 0.0f, 0.4f);
    });
    std::vector<int32_t> st = {0, 4};
    Buffer starts = dev.buffer(std::span<const int32_t>(st));
    dev.run([&](Encoder& enc) {
        model.gather(enc, world.ring, world.R, starts, K);
        model.forward(enc);
        model.backward(enc);
    });
    uint32_t BT = B * T;
    std::vector<float> losses = dev.read(model.a["losses"], BT);
    std::vector<float> logits = dev.read(model.a["logits"], size_t{BT} * P);
    std::vector<float> target = dev.read(model.target, size_t{BT} * P);
    std::vector<float> inp = dev.read(model.inp, size_t{BT} * P);
    std::vector<float> grads = dev.read(model.g, model.n_params());
    double loss = examples::mean(losses, 0, BT), ref = 0.0, lit = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        double e = double(logits[i]) - target[i];
        ref += e * e;
        lit += target[i] > 0 ? 1 : 0;
    }
    ref /= static_cast<double>(logits.size());
    double rel = std::fabs(loss - ref) / ref;
    bool ok = rel < 1e-5 && std::isfinite(loss);
    for (float x : grads) ok &= std::isfinite(x);
    std::printf("loss slang %.6f  mean squared error of the predictions read back %.6f  relative difference %.1e  "
                "(pixels lit in the targets %.3f)\n",
                loss, ref, rel, lit / static_cast<double>(target.size()));
    for (const auto& e : model.layout().entries()) {
        double mx = 0.0;
        for (size_t i = 0; i < e.size; ++i) mx = std::max(mx, std::fabs(double(grads[e.offset + i])));
        std::printf("grad %-9s max abs %.3e\n", e.name.c_str(), mx);
    }
    if (!o.dump.empty()) {
        examples::Dump dump(o.dump);
        dump.add("params", params);
        dump.add("ring", dev.read(world.ring));
        dump.add("starts", st);
        dump.add("inp", inp);
        dump.add("target", target);
        dump.add("logits", logits);
        dump.add("losses", losses);
        dump.add("grads", grads);
        std::printf("wrote %s\n", o.dump.c_str());
    }
    std::printf("%s\n", ok ? "all ok" : "FAILED");
    return ok ? 0 : 1;
}

int run(const Options& o) {
    Device dev(backend_from_string(o.device), {WORLDMODEL_DIR});
    uint32_t K = o.K, B = o.B, T = K * 64;
    GPT2Config cfg{P, T, static_cast<uint32_t>(o.L), static_cast<uint32_t>(o.NH), static_cast<uint32_t>(o.C), 0};
    std::vector<float> params = gpt2_init(cfg, o.seed);
    FrameModel model(dev, cfg, B, T, params, matmul_kind_from_string(o.mm));
    World world(model, o.balls, static_cast<float>(o.radius), o.R, o.seed);
    std::vector<int> switches = examples::parse_ints(o.switches);
    Buffer starts = dev.buffer(B);
    Rng rng(o.seed + 1);
    uint32_t BT = B * T;

    // fixed probe windows from both regimes, from worlds with their own seeds
    struct Probe {
        std::unique_ptr<World> world;
        std::vector<int32_t> starts;
    };
    std::map<std::string, Probe> probes;
    for (int i = 0; i < 2; ++i) {
        float gy = static_cast<float>(i == 0 ? o.g : -o.g);
        Probe pr{std::make_unique<World>(model, o.balls, static_cast<float>(o.radius), 64, 1000 + i), {}};
        dev.run([&](Encoder& enc) {
            for (int f = 0; f < 64; ++f) pr.world->encode_step(enc, 0.0f, gy);
        });
        for (uint32_t b = 0; b < B; ++b) {  // np.linspace(0, 64 - K - 1, B) truncated to integers
            double v = B > 1 ? (64.0 - K - 1) * b / (B - 1) : 0.0;
            pr.starts.push_back(static_cast<int32_t>(v));
        }
        probes[i == 0 ? "A" : "B"] = std::move(pr);
    }
    auto evaluate = [&](Probe& pr) {
        dev.upload(starts, std::span<const int32_t>(pr.starts));
        dev.run([&](Encoder& enc) {
            model.gather(enc, pr.world->ring, pr.world->R, starts, K);
            model.forward(enc);
        });
        return std::make_pair(examples::mean(dev.read(model.a["losses"], BT), 0, BT),
                              examples::mean(dev.read(model.copy_losses, BT), 0, BT));
    };

    std::string name = o.name.empty() ? "worldmodel-" + o.device + "-" + o.mode : o.name;
    std::filesystem::create_directories(o.out);
    examples::JsonLog log(o.out + "/" + name + ".jsonl");
    log.record({{"config",
                 {{"device", o.device}, {"mm", o.mm}, {"mode", o.mode}, {"frames", o.frames}, {"switch", o.switches},
                  {"freeze_at", o.freeze_at}, {"K", o.K}, {"B", o.B}, {"L", o.L}, {"NH", o.NH}, {"C", o.C},
                  {"lr", o.lr}, {"warmup", o.warmup}, {"balls", o.balls}, {"radius", o.radius}, {"g", o.g},
                  {"R", o.R}, {"probe_every", o.probe_every}, {"seed", o.seed}, {"name", name},
                  {"save_frames", o.save_frames}, {"T", T},
                  {"n_params", params.size()}, {"adapter", dev.adapter_name()}, {"host", "c++"}}}});
    std::printf("%s: %.2fM parameters, %u x %u tokens per step, %s\n", name.c_str(), params.size() / 1e6, B, T,
                dev.adapter_name().c_str());
    std::vector<double> times;
    for (int frame = 0; frame < o.frames; ++frame) {
        int flips = 0;
        for (int s : switches) flips += frame >= s ? 1 : 0;
        const char* regime = flips % 2 ? "B" : "A";
        float gy = static_cast<float>(flips % 2 ? -o.g : o.g);
        int newest = static_cast<int>(world.t);
        int s0 = newest - static_cast<int>(K);
        if (s0 < 0) {  // fill the ring with the first frames
            dev.run([&](Encoder& enc) { world.encode_step(enc, 0.0f, gy); });
            continue;
        }
        int lo = std::max(0, newest - o.R + 1);
        std::vector<int32_t> st = {s0};
        for (uint32_t b = 1; b < B; ++b) st.push_back(lo + static_cast<int32_t>(rng.below(s0 + 1 - lo)));
        dev.upload(starts, std::span<const int32_t>(st));
        bool train = o.mode == "full" && (o.freeze_at < 0 || frame < o.freeze_at);
        float lr = static_cast<float>(o.lr * std::min(1.0, (frame + 1.0) / o.warmup));

        auto t0 = std::chrono::steady_clock::now();
        dev.run([&](Encoder& enc) {
            world.encode_step(enc, 0.0f, gy);
            if (o.mode == "world") return;
            model.gather(enc, world.ring, world.R, starts, K);
            model.forward(enc);
            if (train) {
                model.backward(enc);
                model.adamw(enc, {lr, 0.9f, 0.95f, 1e-8f, 0.0f});
            }
        });
        dev.wait();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        times.push_back(ms);
        if (o.mode == "world") continue;
        std::vector<float> losses = dev.read(model.a["losses"], BT);
        std::vector<float> copy = dev.read(model.copy_losses, BT);
        double live = examples::mean(losses, 0, T), live_copy = examples::mean(copy, 0, T);
        log.record({{"frame", frame}, {"regime", regime}, {"live", live}, {"copy", live_copy},
                    {"batch", examples::mean(losses, 0, BT)}, {"ms", ms}});
        if (frame % o.probe_every == 0) {
            auto [pa, pac] = evaluate(probes["A"]);
            auto [pb, pbc] = evaluate(probes["B"]);
            log.record({{"frame", frame}, {"probe_A", pa}, {"probe_B", pb}, {"probe_A_copy", pac},
                        {"probe_B_copy", pbc}});
            std::printf("frame %5d %s  live %.5f (copy %.5f)  probe A %.5f  probe B %.5f  %5.1f ms\n", frame, regime,
                        live, live_copy, pa, pb, ms);
        }
    }
    std::vector<double> t(times.begin() + std::min<size_t>(20, times.size()), times.end());
    size_t over = 0;
    for (double x : t) over += x > 1000.0 / 60.0 ? 1 : 0;
    json summary = {{"name", name},
                    {"frames", o.frames},
                    {"median_ms", examples::median(t)},
                    {"p99_ms", examples::percentile(t, 99)},
                    {"over_16_7", t.empty() ? 0.0 : static_cast<double>(over) / t.size()}};
    log.record({{"summary", summary}});
    std::printf("%s\n", summary.dump().c_str());
    if (o.save_frames) {
        examples::save_npy(o.out + "/" + name + "-frames.npy", read_frames(dev, world, world.t - 8, 8), {8, 64, 64});
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    Options o;
    o.what = args.positional().empty() ? "run" : args.positional()[0];
    o.device = args.str("device", to_string(default_backend()));
    o.mm = args.str("mm", o.device == "metal" ? "coop" : "tiled");
    o.mode = args.str("mode", "full");  // train in the loop, predict without training, or run the world alone
    o.frames = args.integer("frames", 6000);
    o.switches = args.str("switch", "2000,4000");  // frames where gravity flips sign
    o.freeze_at = args.integer("freeze-at", -1);   // stop training from this frame, for the frozen baseline
    o.K = args.integer("K", 4);                    // frames per window
    o.B = args.integer("B", 4);
    o.L = args.integer("L", 2);
    o.NH = args.integer("NH", 4);
    o.C = args.integer("C", 128);
    o.lr = args.real("lr", 5e-4);
    o.warmup = args.integer("warmup", 100);
    o.balls = args.integer("balls", 6);
    o.radius = args.real("radius", 4.0);
    o.g = args.real("g", 0.4);  // gravity in pixels per frame squared
    o.R = args.integer("R", 512);  // frames kept in the ring buffer for replay
    o.probe_every = args.integer("probe-every", 100);
    o.seed = args.integer("seed", 0);
    o.name = args.str("name", "");
    o.out = args.str("out", "runs");
    o.dump = args.str("dump", "");
    o.save_frames = args.flag("save-frames");  // write the last 8 frames as a .npy file next to the log
    args.check_unused();
    if (o.what == "check") return check(o);
    if (o.what == "run") return run(o);
    std::fprintf(stderr, "usage: worldmodel_loop check|run [options]\n");
    return 2;
}
