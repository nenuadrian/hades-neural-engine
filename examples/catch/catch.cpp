// The game loop, where an agent learns a world model of catch while it plays and plans its moves with that model.
//
// Each frame encodes one command buffer, which steps the game with the action chosen in the frame before, renders the
// new frame into a ring buffer, trains the world model on a batch of windows from that buffer, rolls N candidate
// plans of H actions through the model and picks the next action. All of it runs as Slang kernels on one device, and
// apart from the probes the loop reads back from the GPU once per 254 frames. The rules change at the frames given by
// --switch, either by swapping the left and right controls or by adding a side wind, and the world model has to
// learn the new rules from play.
//
// The world model is the GPT-2 of hne_shaders with patch tokens, on frames of 32 x 32 pixels in two channels (ball
// and paddle) cut into 16 patches of 8 x 8. A token carries the 128 pixel values of its patch and a one-hot of the
// action taken from its frame, and predicts the pixels of the same patch one frame later. The planner scores a plan
// by the distance between paddle and ball in the predicted frames, weighted by the height of the ball, and the
// baselines replace it with the true game (oracle), a rule that moves the paddle towards the ball with the normal
// controls (heuristic), or random actions. This is a port of worldmodel/game.py of the shaders project, and its logs
// hold the records that analyze_game.py of that project reads.
//
//     catch_agent check [--dump file]
//     catch_agent run --policy model --frames 12000 --switch 3000,6000,9000 --out runs

#include <hne/shaders/data.hpp>
#include <hne/shaders/gpt2.hpp>

#include "../common/args.hpp"
#include "../worldmodel/common.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>

using namespace hne::shaders;
using nlohmann::json;

namespace {

constexpr uint32_t GW = 32, NPATCH = 16, PIX = 128, TV = 160;
constexpr uint32_t FT = NPATCH * TV;  // floats per frame
constexpr double BALL_R = 2.0, PAD_W = 8.0, PAD_Y = 30.0, VMAX = 2.5, VX0 = 1.0, VY0 = 0.3;
const char* const kGameKernels[] = {"game_step",         "write_action",   "render",         "heuristic_policy",
                                    "random_policy",     "gather_frames",  "pixel_mse_forward",
                                    "pixel_mse_backward", "sample_plans",  "oracle_plan",    "rollout_init",
                                    "gather_rollout",    "rollout_write",  "score_step",     "choose"};

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// GPT-2 blocks on patch tokens with actions, trained with a mean squared error on the pixels of the next frame. With
// predict_only the model computes predictions alone, which is how the planner uses it, sharing the parameters of the
// trained model.
class GameModel : public GPT2 {
public:
    GameModel(Device& dev, const GPT2Config& cfg, uint32_t B, uint32_t T, std::span<const float> params,
              MatMulKind mm)
        : GPT2(dev, cfg, B, T, params, mm), mm_kind(mm) {
        setup();
    }
    GameModel(Device& dev, const GPT2Config& cfg, uint32_t B, uint32_t T, const Buffer& shared, MatMulKind mm,
              bool predict)
        : GPT2(dev, cfg, B, T, shared, mm), mm_kind(mm), predict_only(predict) {
        setup();
    }

    void gk(Encoder& enc, const char* name, uint32_t threads, std::initializer_list<Arg> args) {
        k_game_.at(name).dispatch(enc, threads, args);
    }

    void embed_forward(Encoder& enc) override {
        uint32_t C = cfg_.C, BT = B_ * T_;
        (*mm_nn)(enc, inp, p, a["encoded"], BT, C, TV, {TV, 1}, {C, 1}, {.offs = {0, po("wte"), 0}});
        k_add_positions_.dispatch(
            enc, BT * C, {{"x", a["encoded"]}, {"p", p}, {"wpeOff", po("wpe")}, {"BT", BT}, {"T", T_}, {"C", C}});
    }

    void loss_forward(Encoder& enc) override {
        if (predict_only) return;
        uint32_t BT = B_ * T_;
        gk(enc, "pixel_mse_forward", BT,
           {{"losses", a["losses"]}, {"pred", a["logits"]}, {"target", target}, {"rows", BT}});
        // the error of predicting the patches unchanged, as a baseline
        gk(enc, "pixel_mse_forward", BT, {{"losses", copy_losses}, {"pred", inp}, {"target", target}, {"rows", BT}});
    }

    void loss_backward(Encoder& enc) override {
        uint32_t BT = B_ * T_;
        gk(enc, "pixel_mse_backward", BT * TV,
           {{"dpred", d["logits"]}, {"pred", a["logits"]}, {"target", target}, {"n", BT * TV},
            {"scale", 2.0f / static_cast<float>(PIX * BT)}});
    }

    void embed_backward(Encoder& enc) override {
        uint32_t C = cfg_.C, BT = B_ * T_;
        (*mm_tn)(enc, inp, d["x"], g, TV, C, BT, {1, TV}, {C, 1}, {.beta = 1.0f, .offs = {0, 0, po("wte")}});
        k_positions_backward_.dispatch(
            enc, T_ * C, {{"g", g}, {"dout", d["x"]}, {"wpeOff", po("wpe")}, {"B", B_}, {"T", T_}, {"C", C}});
    }

    void gather(Encoder& enc, const Buffer& ring, uint32_t R, const Buffer& starts, uint32_t K) {
        gk(enc, "gather_frames", B_ * K * FT,
           {{"inp", inp}, {"target", target}, {"ring", ring}, {"starts", starts}, {"R", R}, {"B", B_}, {"K", K}});
    }

    MatMulKind mm_kind;
    bool predict_only = false;
    Buffer inp, target, copy_losses;

private:
    void setup() {
        if (cfg_.V != TV) throw std::invalid_argument("GameModel needs V = 160, the values of a token");
        for (const char* name : kGameKernels) k_game_[name] = dev_.kernel("game", name);
        k_add_positions_ = dev_.kernel("world", "add_positions");
        k_positions_backward_ = dev_.kernel("world", "positions_backward");
        uint32_t BT = B_ * T_;
        inp = dev_.buffer(size_t{BT} * TV);
        target = dev_.buffer(size_t{BT} * TV);
        copy_losses = dev_.buffer(BT);
    }

    std::map<std::string, Kernel> k_game_;
    Kernel k_add_positions_, k_positions_backward_;
};

struct Rules {
    float ctrl = 1.0f, speed = 1.5f, gx = 0.0f, gy = 0.04f;
};

// Catch, stepped and rendered by Slang kernels into a ring buffer of R frames, with the action in act.
class Game {
public:
    Game(GameModel& model, uint32_t ring_frames, uint32_t game_seed) : R(ring_frames), seed(game_seed), m_(model) {
        Rng rng(game_seed);
        double x = 6.0 + 20.0 * rng.uniform();
        double vx = -VX0 + 2.0 * VX0 * rng.uniform();
        std::vector<float> s = {static_cast<float>(x), 3.0f, static_cast<float>(vx), static_cast<float>(VY0),
                                16.0f, 0.0f, 0.0f, 0.0f};
        Device& dev = model.device();
        state = dev.buffer(std::span<const float>(s));
        std::vector<int32_t> zero = {0};
        act = dev.buffer(std::span<const int32_t>(zero));
        ring = dev.buffer(size_t{R} * FT);
    }

    void encode_step(Encoder& enc, const Rules& r) {
        if (t > 0) {  // the action taken from the newest frame goes into its tokens
            m_.gk(enc, "write_action", 32, {{"ring", ring}, {"frameOff", ((t - 1) % R) * FT}, {"act", act}});
        }
        m_.gk(enc, "game_step", 32,
              {{"state", state}, {"act", act}, {"seed", seed}, {"frame", t}, {"ctrl", r.ctrl}, {"speed", r.speed},
               {"gx", r.gx}, {"gy", r.gy}});
        m_.gk(enc, "render", FT, {{"ring", ring}, {"frameOff", (t % R) * FT}, {"state", state}});
        ++t;
    }

    void encode_policy(Encoder& enc, const std::string& policy, float eps, uint32_t pseed) {
        if (policy == "heuristic") {
            m_.gk(enc, "heuristic_policy", 32,
                  {{"state", state}, {"act", act}, {"eps", eps}, {"seed", pseed}, {"frame", t}});
        } else {
            m_.gk(enc, "random_policy", 32, {{"act", act}, {"seed", pseed}, {"frame", t}});
        }
    }

    uint32_t R, seed;
    Buffer state, act, ring;
    uint32_t t = 0;  // frames rendered so far, and the index of the next one

private:
    GameModel& m_;
};

// Random-shooting model-predictive control over N plans of H actions, with the world model or the true game.
class Planner {
public:
    Planner(GameModel& model, uint32_t plans_n, uint32_t steps, uint32_t window)
        : N(plans_n), H(steps), K(window),
          m(model.device(), model.config(), plans_n, window * NPATCH, model.p, model.mm_kind, true) {
        Device& dev = model.device();
        plans = dev.buffer(size_t{N} * H);
        prev = dev.buffer(H);
        J = dev.buffer(N);
        best = dev.buffer(2);
        rb = dev.buffer(size_t{N} * (K + H) * FT);
    }

    void encode(Encoder& enc, Game& game, const std::string& kind, float eps, uint32_t seed, const Rules& r) {
        uint32_t newest = game.t - 1;
        m.gk(enc, "sample_plans", N,
             {{"plans", plans}, {"prev", prev}, {"N", N}, {"H", H}, {"seed", seed}, {"frame", game.t}});
        if (kind == "oracle") {
            m.gk(enc, "oracle_plan", N,
                 {{"state", game.state}, {"plans", plans}, {"J", J}, {"N", N}, {"H", H}, {"ctrl", r.ctrl},
                  {"speed", r.speed}, {"gx", r.gx}, {"gy", r.gy}});
        } else {
            m.fill(enc, J, 0, N, 0.0f);
            m.gk(enc, "rollout_init", N * K * FT,
                 {{"rb", rb}, {"ring", game.ring}, {"plans", plans}, {"newest", newest}, {"R", game.R}, {"N", N},
                  {"H", H}, {"K", K}});
            for (uint32_t h = 0; h < H; ++h) {
                m.gk(enc, "gather_rollout", N * K * FT,
                     {{"inp", m.inp}, {"rb", rb}, {"h", h}, {"N", N}, {"H", H}, {"K", K}});
                m.forward(enc);
                m.gk(enc, "rollout_write", N * FT,
                     {{"rb", rb}, {"logits", m.a["logits"]}, {"plans", plans}, {"h", h}, {"N", N}, {"H", H},
                      {"K", K}});
                m.gk(enc, "score_step", N, {{"J", J}, {"rb", rb}, {"slot", h + K}, {"N", N}, {"KH", K + H}});
            }
        }
        m.gk(enc, "choose", 32,
             {{"J", J}, {"plans", plans}, {"prev", prev}, {"act", game.act}, {"best", best}, {"N", N}, {"H", H},
              {"eps", eps}, {"seed", seed}, {"frame", game.t}});
    }

    uint32_t N, H, K;
    GameModel m;
    Buffer plans, prev, J, best, rb;
};

struct Options {
    std::string what, device, mm, policy, switches, change, name, out, dump;
    bool learn, sync;
    int frames, freeze_at, K, B, N, H, L, NH, C, warmup, R, probe_every, print_every, seed;
    double wind, speed, gy, eps, lr;
};

Rules rules_for(const Options& o, char regime) {
    Rules r;
    r.speed = static_cast<float>(o.speed);
    r.gy = static_cast<float>(o.gy);
    if (regime == 'B') {
        if (o.change == "controls") {
            r.ctrl = -1.0f;
        } else {
            r.gx = static_cast<float>(o.wind);
        }
    }
    return r;
}

// Reference copies of the game and the planner objective, for the check.

uint32_t pcg(uint32_t v) {
    uint32_t s = v * 747796405u + 2891336453u;
    uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

double rnd(uint32_t a, uint32_t b, uint32_t c) { return (pcg(a ^ pcg(b ^ pcg(c))) >> 8) / 16777216.0; }

// One frame of the game in double precision, which game.slang computes in single precision. It returns 0 while the
// ball falls, 1 for a catch and 2 for a miss.
int advance(std::array<double, 4>& ball, double& px, int a, const Rules& r) {
    double dx = a == 1 ? -r.speed * r.ctrl : (a == 2 ? r.speed * r.ctrl : 0.0);
    px = std::min(std::max(px + dx, PAD_W / 2), GW - PAD_W / 2);
    double vx = std::clamp(ball[2] + r.gx, -VMAX, VMAX), vy = std::clamp(ball[3] + r.gy, -VMAX, VMAX);
    double x = ball[0] + vx, y = ball[1] + vy, hi = GW - BALL_R;
    if (x < BALL_R) x = 2 * BALL_R - x, vx = -vx;
    if (x > hi) x = 2 * hi - x, vx = -vx;
    if (y < BALL_R) y = 2 * BALL_R - y, vy = -vy;
    ball = {x, y, vx, vy};
    if (y + BALL_R < PAD_Y) return 0;
    return std::fabs(x - px) <= PAD_W / 2 + BALL_R ? 1 : 2;
}

std::array<double, 4> spawn(uint32_t seed, uint32_t frame) {
    double x = BALL_R + 2 + (GW - 2 * BALL_R - 4) * rnd(seed, frame, 1);
    return {x, BALL_R + 1, (2 * rnd(seed, frame, 2) - 1) * VX0, VY0};
}

// The score_step term of one frame of FT values, in double precision.
double score_frame(const float* fr) {
    double mb = 0, sbx = 0, sby = 0, mp = 0, spx = 0;
    for (uint32_t p = 0; p < NPATCH; ++p) {
        for (uint32_t q = 0; q < 64; ++q) {
            double x = (p % 4) * 8 + q % 8 + 0.5, y = (p / 4) * 8 + q / 8 + 0.5;
            double b = fr[p * TV + q], d = fr[p * TV + 64 + q];
            b = b > 0.2 ? b : 0.0;
            d = d > 0.2 ? d : 0.0;
            mb += b, sbx += b * x, sby += b * y, mp += d, spx += d * x;
        }
    }
    if (mb <= 1 || mp <= 1) return 0.0;
    return -std::clamp(sby / mb / GW, 0.0, 1.0) * std::fabs(spx / mp - sbx / mb);
}

// The game against its double-precision copy, one training step whose loss is compared with the error of the
// predictions read back, and one planning step whose rollout is compared with fresh forward passes, whose scores are
// compared with a CPU reference and whose choice is compared with the best plan. --dump writes the buffers of all
// three, which the Python implementation can replay and compare bit for bit.
int check(const Options& o) {
    Device dev(backend_from_string(o.device), {CATCH_DIR, WORLDMODEL_DIR});
    uint32_t K = 2, B = 2, N = 4, H = 3, T = K * NPATCH;
    GPT2Config cfg{TV, T, 2, 2, 64, 0};
    std::vector<float> params = gpt2_init(cfg, 1);
    GameModel model(dev, cfg, B, T, params, matmul_kind_from_string(o.mm));
    Game game(model, 16, 3);
    Rules rules{-1.0f, 1.5f, 0.01f, 0.04f};
    bool ok = true;

    // the game, 40 frames of random actions against the double-precision copy
    std::vector<float> state0 = dev.read(game.state, 8);
    std::array<double, 4> ball = {state0[0], state0[1], state0[2], state0[3]};
    double px = state0[4];
    std::array<int, 2> caught = {0, 0};
    int a = 0;
    std::vector<int32_t> actions;
    for (uint32_t f = 0; f < 40; ++f) {
        dev.run([&](Encoder& enc) {
            game.encode_step(enc, rules);
            game.encode_policy(enc, "random", 0.0f, 5);
        });
        int e = advance(ball, px, a, rules);
        if (e) {
            caught[e - 1] += 1;
            ball = spawn(game.seed, f);
        }
        a = dev.read_int(game.act, 1)[0];
        actions.push_back(a);
    }
    std::vector<float> s = dev.read(game.state, 8);
    double err = 0;
    for (int i = 0; i < 4; ++i) err = std::max(err, std::fabs(s[i] - ball[i]));
    err = std::max(err, std::fabs(s[4] - px));
    ok &= err < 1e-3 && s[5] == caught[0] && s[6] == caught[1];
    std::printf("game after 40 frames: max state difference %.2e, catches and misses [%g %g] against [%d %d]\n", err,
                s[5], s[6], caught[0], caught[1]);

    // one training step
    std::vector<int32_t> st = {3, 9};
    Buffer starts = dev.buffer(std::span<const int32_t>(st));
    dev.run([&](Encoder& enc) {
        model.gather(enc, game.ring, game.R, starts, K);
        model.forward(enc);
        model.backward(enc);
    });
    uint32_t BT = B * T;
    std::vector<float> losses = dev.read(model.a["losses"], BT);
    std::vector<float> logits = dev.read(model.a["logits"], size_t{BT} * TV);
    std::vector<float> inp = dev.read(model.inp, size_t{BT} * TV);
    std::vector<float> target = dev.read(model.target, size_t{BT} * TV);
    std::vector<float> grads = dev.read(model.g, model.n_params());
    double loss = examples::mean(losses, 0, BT), ref = 0;
    for (size_t r = 0; r < BT; ++r) {
        for (uint32_t k = 0; k < PIX; ++k) {
            double e = double(logits[r * TV + k]) - target[r * TV + k];
            ref += e * e;
        }
    }
    ref /= double(BT) * PIX;
    double rel = std::fabs(loss - ref) / ref;
    bool finite = true;
    for (float x : grads) finite &= std::isfinite(x);
    ok &= rel < 1e-5 && finite;
    std::printf("loss slang %.6f  mean squared error of the predictions read back %.6f  relative difference %.1e, "
                "gradients %s\n",
                loss, ref, rel, finite ? "finite" : "NOT FINITE");

    // one planning step
    Planner planner(model, N, H, K);
    dev.run([&](Encoder& enc) { planner.encode(enc, game, "model", 0.0f, 11, rules); });
    std::vector<float> rb = dev.read(planner.rb, size_t{N} * (K + H) * FT);
    std::vector<int32_t> plans = dev.read_int(planner.plans, size_t{N} * H);
    std::vector<float> J = dev.read(planner.J, N);
    int act = dev.read_int(game.act, 1)[0];
    // the predicted frames against fresh forward passes over the windows they came from
    double worst = 0;
    bool actions_ok = true;
    for (uint32_t h = 0; h < H; ++h) {
        dev.run([&](Encoder& enc) {
            planner.m.gk(enc, "gather_rollout", N * K * FT,
                         {{"inp", planner.m.inp}, {"rb", planner.rb}, {"h", h}, {"N", N}, {"H", H}, {"K", K}});
            planner.m.forward(enc);
        });
        std::vector<float> lg = dev.read(planner.m.a["logits"], size_t{N} * T * TV);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t tok = 0; tok < NPATCH; ++tok) {
                for (uint32_t k = 0; k < TV; ++k) {
                    float got = rb[((size_t{n} * (K + H) + h + K) * FT) + tok * TV + k];
                    if (k < PIX) {
                        float want = std::clamp(lg[(size_t{n} * T + T - NPATCH + tok) * TV + k], 0.0f, 1.0f);
                        worst = std::max(worst, double(std::fabs(got - want)));
                    } else {
                        float want = (h + 1 < H && int(k - PIX) == plans[n * H + h + 1]) ? 1.0f : 0.0f;
                        actions_ok &= got == want;
                    }
                }
            }
        }
    }
    double jd = 0;
    std::vector<double> Jref(N);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t h = 0; h < H; ++h) Jref[n] += score_frame(&rb[(size_t{n} * (K + H) + h + K) * FT]);
        jd = std::max(jd, std::fabs(J[n] - Jref[n]));
    }
    uint32_t bi = 0;
    for (uint32_t n = 1; n < N; ++n) bi = J[n] > J[bi] ? n : bi;
    ok &= worst < 1e-4 && actions_ok && jd < 1e-3 && act == plans[bi * H];
    std::printf("rollout of %u plans over %u steps: max difference from fresh forward passes %.2e, action values %s, "
                "scores [",
                N, H, worst, actions_ok ? "as planned" : "WRONG");
    for (uint32_t n = 0; n < N; ++n) std::printf("%s%.7f", n ? " " : "", J[n]);
    std::printf("] against the CPU [");
    for (uint32_t n = 0; n < N; ++n) std::printf("%s%.4f", n ? " " : "", Jref[n]);
    std::printf("], chosen action %d, first action of the best plan %d\n", act, plans[bi * H]);

    if (!o.dump.empty()) {
        examples::Dump dump(o.dump);
        dump.add("params", params);
        dump.add("state0", state0);
        dump.add("actions", actions);
        dump.add("state", s);
        dump.add("ring", dev.read(game.ring));
        dump.add("starts", st);
        dump.add("inp", inp);
        dump.add("target", target);
        dump.add("logits", logits);
        dump.add("losses", losses);
        dump.add("copy_losses", dev.read(model.copy_losses, BT));
        dump.add("grads", grads);
        dump.add("rb", rb);
        dump.add("plans", plans);
        dump.add("J", J);
        dump.add("act", std::vector<int32_t>{act});
        std::printf("wrote %s\n", o.dump.c_str());
    }
    std::printf("%s\n", ok ? "all ok" : "FAILED");
    return ok ? 0 : 1;
}

// The loop.

int run(const Options& o) {
    Device dev(backend_from_string(o.device), {CATCH_DIR, WORLDMODEL_DIR});
    uint32_t K = o.K, B = o.B, N = o.N, H = o.H, T = K * NPATCH;
    GPT2Config cfg{TV, T, static_cast<uint32_t>(o.L), static_cast<uint32_t>(o.NH), static_cast<uint32_t>(o.C), 0};
    std::vector<float> params = gpt2_init(cfg, o.seed);
    GameModel model(dev, cfg, B, T, params, matmul_kind_from_string(o.mm));
    Game game(model, o.R, o.seed);
    std::unique_ptr<Planner> planner;
    if (o.policy == "model" || o.policy == "oracle") planner = std::make_unique<Planner>(model, N, H, K);
    bool learn = o.policy == "model" || o.learn;
    std::vector<int> switches = examples::parse_ints(o.switches);
    Buffer starts = dev.buffer(B);
    Rng rng(o.seed + 1);
    uint32_t pseed = static_cast<uint32_t>(o.seed) * 7919u + 17u;  // the seed of the random choices of the policies
    uint32_t BT = B * T;

    // fixed probe windows from both regimes, from games of random play with their own seeds
    struct Probe {
        std::unique_ptr<Game> game;
        std::vector<int32_t> starts;
    };
    std::map<char, Probe> probes;
    for (char regime : {'A', 'B'}) {
        Probe pr{std::make_unique<Game>(model, 64, regime == 'A' ? 1000 : 1001), {}};
        Rules r = rules_for(o, regime);
        dev.run([&](Encoder& enc) {
            for (int f = 0; f < 64; ++f) {
                pr.game->encode_step(enc, r);
                pr.game->encode_policy(enc, "random", 0.0f, 77);
            }
        });
        for (uint32_t b = 0; b < B; ++b) {  // np.linspace(0, 64 - K - 1, B) truncated to integers
            double v = B > 1 ? (64.0 - K - 1) * b / (B - 1) : 0.0;
            pr.starts.push_back(static_cast<int32_t>(v));
        }
        probes[regime] = std::move(pr);
    }
    auto evaluate = [&](Probe& pr) {
        dev.upload(starts, std::span<const int32_t>(pr.starts));
        dev.run([&](Encoder& enc) {
            model.gather(enc, pr.game->ring, pr.game->R, starts, K);
            model.forward(enc);
        });
        std::vector<float> lo = dev.read(model.a["losses"], BT), co = dev.read(model.copy_losses, BT);
        double sl = 0, sc = 0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t t = T - NPATCH; t < T; ++t) sl += lo[b * T + t], sc += co[b * T + t];
        }
        return std::make_pair(sl / (B * NPATCH), sc / (B * NPATCH));
    };

    std::string name = o.name.empty() ? "game-" + o.device + "-" + o.policy : o.name;
    std::filesystem::create_directories(o.out);
    examples::JsonLog log(o.out + "/" + name + ".jsonl");
    log.record({{"config",
                 {{"what", o.what}, {"device", o.device}, {"mm", o.mm}, {"policy", o.policy}, {"learn", o.learn},
                  {"frames", o.frames}, {"switch", o.switches}, {"change", o.change}, {"wind", o.wind},
                  {"speed", o.speed}, {"gy", o.gy}, {"freeze_at", o.freeze_at}, {"eps", o.eps}, {"K", o.K},
                  {"B", o.B}, {"N", o.N}, {"H", o.H}, {"L", o.L}, {"NH", o.NH}, {"C", o.C}, {"lr", o.lr},
                  {"warmup", o.warmup}, {"R", o.R}, {"probe_every", o.probe_every}, {"print_every", o.print_every},
                  {"sync", o.sync}, {"seed", o.seed}, {"name", name}, {"T", T}, {"n_params", params.size()},
                  {"adapter", dev.adapter_name()}, {"host", "c++"}}}});
    std::printf("%s: %.2fM parameters, %u x %u tokens per training step, %u plans of %u steps, %s\n", name.c_str(),
                params.size() / 1e6, B, T, N, H, dev.adapter_name().c_str());

    // Frames are pipelined as in a game engine. The CPU encodes and submits frame f while the GPU runs frame f - 1,
    // which works because the agent chooses its action on the GPU, and two buffers of window starts keep the CPU from
    // overwriting the starts of a frame in flight. Each frame copies the game state and the live losses into a log
    // ring on the GPU, which the CPU reads once per LOG - 2 frames. --sync waits for the frame it submitted instead.
    constexpr uint32_t LOG = 256, ROW = 8 + 2 * NPATCH;
    Buffer glog = dev.buffer(size_t{LOG} * ROW);
    std::array<Buffer, 2> starts2 = {starts, dev.buffer(B)};
    std::map<int, uint64_t> ids;
    std::map<int, double> encode_ms, done;
    struct Pending {
        int frame;
        char regime;
        bool predict;
    };
    std::vector<Pending> pending;

    auto flush = [&]() {
        dev.wait();
        std::vector<float> rows = dev.read(glog, size_t{LOG} * ROW);
        for (const Pending& pd : pending) {
            const float* r = &rows[size_t(pd.frame % LOG) * ROW];
            json row = {{"frame", pd.frame},
                        {"regime", std::string(1, pd.regime)},
                        {"catches", int(r[5])},
                        {"misses", int(r[6])},
                        {"event", int(r[7])},
                        {"encode_ms", encode_ms[pd.frame]}};
            bool has_period = done.count(pd.frame) && done.count(pd.frame - 1);
            double period = has_period ? done[pd.frame] - done[pd.frame - 1] : 0.0;
            if (has_period) row["period_ms"] = period;
            double live = 0, copy = 0;
            if (pd.predict) {
                for (uint32_t i = 0; i < NPATCH; ++i) live += r[8 + i], copy += r[8 + NPATCH + i];
                live /= NPATCH, copy /= NPATCH;
                row["live"] = live;
                row["copy"] = copy;
            }
            log.record(row);
            if (pd.frame % o.print_every == 0) {
                std::printf("frame %6d %c  caught %5d  missed %5d", pd.frame, pd.regime, int(r[5]), int(r[6]));
                if (pd.predict) std::printf("  live %.3f of copy", live / std::max(copy, 1e-9));
                if (has_period) std::printf("  %5.1f ms per frame", period);
                std::printf("  encode %4.1f ms\n", encode_ms[pd.frame]);
            }
        }
        pending.clear();
    };

    for (int frame = 0; frame < o.frames; ++frame) {
        int changes = 0;
        for (int sw : switches) changes += frame >= sw ? 1 : 0;
        char regime = changes % 2 ? 'B' : 'A';
        Rules rules = rules_for(o, regime);
        uint32_t newest = game.t;  // the index of the frame rendered in this command buffer
        bool predict = learn && newest >= K;
        bool train = predict && (o.freeze_at < 0 || frame < o.freeze_at);
        const Buffer& st_buf = starts2[frame % 2];
        std::vector<int32_t> st;
        if (predict) {
            int s0 = static_cast<int>(newest - K), lo = std::max(0, static_cast<int>(newest) - o.R + 1);
            st.push_back(s0);
            for (uint32_t b = 1; b < B; ++b) st.push_back(lo + static_cast<int32_t>(rng.below(s0 + 1 - lo)));
        }
        float lr = static_cast<float>(o.lr * std::min(1.0, (frame + 1.0) / o.warmup));

        double t0 = now_ms();
        Encoder enc = dev.encoder();
        if (predict) enc.upload(st_buf, 0, std::span<const int32_t>(st));
        game.encode_step(enc, rules);
        if (predict) {
            model.gather(enc, game.ring, game.R, st_buf, K);
            model.forward(enc);
            if (train) {
                model.backward(enc);
                model.adamw(enc, {lr, 0.9f, 0.95f, 1e-8f, 0.0f});
            }
            uint32_t row = (frame % LOG) * ROW;
            enc.copy(glog, row + 8, model.a["losses"], T - NPATCH, NPATCH);
            enc.copy(glog, row + 8 + NPATCH, model.copy_losses, T - NPATCH, NPATCH);
        }
        if (planner && newest >= K) {
            planner->encode(enc, game, o.policy, static_cast<float>(o.eps), pseed, rules);
        } else {
            game.encode_policy(enc, (o.policy == "model" || o.policy == "oracle") ? "random" : o.policy,
                               static_cast<float>(o.eps), pseed);
        }
        enc.copy(glog, size_t{frame % LOG} * ROW, game.state, 0, 8);
        ids[frame] = dev.submit(enc);
        encode_ms[frame] = now_ms() - t0;
        pending.push_back({frame, regime, predict});
        int wait_for = o.sync ? frame : frame - 1;
        if (auto it = ids.find(wait_for); it != ids.end()) {
            dev.wait(it->second);
            ids.erase(it);
            done[wait_for] = now_ms();
        }
        if (pending.size() == LOG - 2 || frame == o.frames - 1) {
            flush();
            if (frame + 1 < o.frames) ids.clear();  // flush waited for all frames, which restarts the pipeline
        }
        if (frame % o.probe_every == 0 && learn && frame >= static_cast<int>(K)) {
            dev.wait();
            auto [pa, pac] = evaluate(probes['A']);
            auto [pb, pbc] = evaluate(probes['B']);
            log.record({{"frame", frame}, {"probe_A", pa}, {"probe_B", pb}, {"probe_A_copy", pac},
                        {"probe_B_copy", pbc}});
            ids.clear();  // the frames after a probe leave the time it took out of their periods
        }
    }
    std::vector<float> s = dev.read(game.state, 8);
    std::vector<double> per, enc_t;
    for (const auto& [f, t] : done) {
        if (f >= 20 && done.count(f - 1)) per.push_back(t - done[f - 1]);
    }
    for (const auto& [f, t] : encode_ms) {
        if (f >= 20) enc_t.push_back(t);
    }
    size_t over = 0;
    for (double x : per) over += x > 1000.0 / 60.0 ? 1 : 0;
    json summary = {{"name", name},
                    {"frames", o.frames},
                    {"catches", int(s[5])},
                    {"misses", int(s[6])},
                    {"median_ms", examples::median(per)},
                    {"p99_ms", examples::percentile(per, 99)},
                    {"over_16_7", per.empty() ? 0.0 : double(over) / per.size()},
                    {"encode_median_ms", examples::median(enc_t)}};
    log.record({{"summary", summary}});
    std::printf("%s\n", summary.dump().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    Options o;
    o.what = args.positional().empty() ? "run" : args.positional()[0];
    o.device = args.str("device", to_string(default_backend()));
    o.mm = args.str("mm", o.device == "metal" ? "coop" : "tiled");
    o.policy = args.str("policy", "model");  // model, oracle, heuristic or random
    o.learn = args.flag("learn");            // train the world model under the other policies too
    o.frames = args.integer("frames", 12000);
    o.switches = args.str("switch", "3000,6000,9000");  // frames where the rules change
    o.change = args.str("change", "controls");          // controls or wind
    o.wind = args.real("wind", 0.03);                   // side wind of the changed rules, pixels per frame squared
    o.speed = args.real("speed", 1.5);                  // paddle speed in pixels per frame
    o.gy = args.real("gy", 0.04);                       // gravity in pixels per frame squared
    o.freeze_at = args.integer("freeze-at", -1);        // stop training from this frame, for the frozen baseline
    o.eps = args.real("eps", 0.1);                      // probability of a random action
    o.K = args.integer("K", 2);                         // frames per window
    o.B = args.integer("B", 8);                         // windows per training step
    o.N = args.integer("N", 64);                        // plans per frame
    o.H = args.integer("H", 8);                         // steps per plan
    o.L = args.integer("L", 2);
    o.NH = args.integer("NH", 4);
    o.C = args.integer("C", 128);
    o.lr = args.real("lr", 5e-4);
    o.warmup = args.integer("warmup", 100);
    o.R = args.integer("R", 1024);  // frames kept in the ring buffer for replay
    o.probe_every = args.integer("probe-every", 100);
    o.print_every = args.integer("print-every", 500);
    o.sync = args.flag("sync");  // wait for a frame to finish before encoding the next
    o.seed = args.integer("seed", 0);
    o.name = args.str("name", "");
    o.out = args.str("out", "runs");
    o.dump = args.str("dump", "");
    args.check_unused();
    if (o.policy != "model" && o.policy != "oracle" && o.policy != "heuristic" && o.policy != "random") {
        std::fprintf(stderr, "unknown policy %s\n", o.policy.c_str());
        return 2;
    }
    if (o.what == "check") return check(o);
    if (o.what == "run") return run(o);
    std::fprintf(stderr, "usage: catch_agent check|run [options]\n");
    return 2;
}
