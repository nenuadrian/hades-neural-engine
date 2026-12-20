#pragma once

// A language model of hne_shaders with its optimizer, shared by the TinyStories trainer and the benchmark. It holds a
// GPT-2 trained by AdamW, or by Muon for the block matrices and AdamW for the rest, or a nanochat model trained by
// nanochat's optimizer, and records a whole training step into one encoder.

#include "args.hpp"

#include <hne/shaders/data.hpp>
#include <hne/shaders/gpt2.hpp>
#include <hne/shaders/muon.hpp>
#include <hne/shaders/nanochat.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace examples {

using namespace hne::shaders;

struct LMOptions {
    std::string model = "gpt2";  // gpt2 or nanochat
    uint32_t V = 50304, Vreal = 50257, L = 6, NH = 6, C = 384, B = 16, T = 256;
    MatMulKind mm = MatMulKind::Tiled;
    std::string optim = "adamw";  // GPT-2 only, adamw or muon
    double lr = 1e-3, wd = 0.0, muon_lr = 0.02, muon_wd = 0.0;
    std::optional<uint32_t> tile, seg, adam_seg;
    uint32_t period = 1;
    bool spectral = false;
    uint64_t seed = 0;

    // Reads --model, --V, --Vreal, --L, --NH, --C, --B, --T, --mm, --optim, --lr, --wd, --muon-lr, --muon-wd,
    // --tile, --period, --seg, --tile-scale, --adam-seg and --seed.
    static LMOptions parse(Args& args, Backend backend) {
        LMOptions o;
        o.model = args.str("model", o.model);
        if (o.model != "gpt2" && o.model != "nanochat") throw std::invalid_argument("--model is gpt2 or nanochat");
        auto u = [&](const char* key, uint32_t fallback) {
            return static_cast<uint32_t>(args.integer(key, static_cast<int>(fallback)));
        };
        o.V = u("V", o.V);
        o.Vreal = u("Vreal", o.Vreal);
        o.L = u("L", o.L);
        o.NH = u("NH", o.NH);
        o.C = u("C", o.C);
        o.B = u("B", o.B);
        o.T = u("T", o.T);
        o.mm = matmul_kind_from_string(args.str("mm", backend == Backend::Metal ? "coop" : "tiled"));
        o.optim = args.str("optim", o.model == "nanochat" ? "muon" : "adamw");
        o.lr = args.real("lr", o.model == "nanochat" ? 1.0 : o.lr);
        o.wd = args.real("wd", o.wd);
        o.muon_lr = args.real("muon-lr", o.muon_lr);
        o.muon_wd = args.real("muon-wd", o.muon_wd);
        auto opt = [&](const char* key) -> std::optional<uint32_t> {
            int v = args.integer(key, 0);
            return v > 0 ? std::optional<uint32_t>(static_cast<uint32_t>(v)) : std::nullopt;
        };
        o.tile = opt("tile");
        o.seg = opt("seg");
        o.adam_seg = opt("adam-seg");
        o.period = u("period", o.period);
        o.spectral = args.str("tile-scale", "frobenius") == "spectral";
        o.seed = static_cast<uint64_t>(args.integer("seed", 0));
        if (o.model == "nanochat" && o.optim != "muon") {
            throw std::invalid_argument("the nanochat model trains with nanochat's Muon and AdamW");
        }
        return o;
    }

    // The model and optimizer part of a run name, as train_tinystories.py writes it.
    [[nodiscard]] std::string tag() const {
        std::string s = (model == "nanochat" ? "nanochat-" : "") + to_string(mm);
        if (optim == "muon" && model == "gpt2") s += "-muon";
        if (tile) s += "-t" + std::to_string(*tile) + "p" + std::to_string(period) + (spectral ? "sp" : "");
        if (seg) s += "-s" + std::to_string(*seg);
        if (adam_seg) s += "-as" + std::to_string(*adam_seg);
        return s;
    }
};

class LM {
public:
    LM(Device& dev, const LMOptions& o) : dev_(dev), o_(o) {
        MuonParams mp;
        mp.lr = o.muon_lr;
        mp.wd = o.muon_wd;
        mp.tile = o.tile;
        mp.period = o.period;
        mp.seg = o.seg;
        mp.spectral_tile_scale = o.spectral;
        if (o.model == "gpt2") {
            gcfg_ = GPT2Config{o.V, o.T, o.L, o.NH, o.C, o.Vreal};
            gpt2_ = std::make_unique<GPT2>(dev, gcfg_, o.B, o.T, gpt2_init(gcfg_, o.seed), o.mm);
            if (o.optim == "muon") {
                auto [groups, ranges] = gpt2_muon_groups(*gpt2_);
                adam_ranges_ = ranges;
                muon_ = std::make_unique<Muon>(*gpt2_, groups, mp);
            }
        } else {
            ncfg_ = NanoChatConfig{};
            ncfg_.V = o.V;
            ncfg_.Vreal = o.Vreal;
            ncfg_.maxT = o.T;
            ncfg_.L = o.L;
            ncfg_.NH = o.NH;
            ncfg_.C = o.C;
            nano_ = std::make_unique<NanoChat>(dev, ncfg_, o.B, o.T, nanochat_init(ncfg_, o.seed), o.mm);
            muon_ = std::make_unique<Muon>(dev, nano_->p, nano_->g, *nano_->mm_nt, *nano_->mm_nn, *nano_->mm_tn,
                                           nano_->muon_groups(), mp);
        }
    }

    // Records the upload of a batch, the forward and backward passes and the update. lr is the learning rate of
    // AdamW for GPT-2, and the Muon rates (and all rates of nanochat) scale by lr over its peak.
    void step(Encoder& enc, std::span<const int32_t> x, std::span<const int32_t> y, double lr) {
        double scale = lr / o_.lr;
        if (gpt2_) {
            GPT2& m = *gpt2_;
            enc.upload(m.tokens, 0, x);
            enc.upload(m.targets, 0, y);
            m.forward(enc);
            m.backward(enc);
            AdamWParams hp{lr, 0.9, 0.95, 1e-8, o_.wd};
            if (o_.adam_seg) {
                m.adamw_seg(enc, hp, adam_ranges_, *o_.adam_seg);
            } else {
                m.adamw(enc, hp, adam_ranges_);
            }
            if (muon_) {
                // momentum warms up from 0.85 to 0.97 over 400 steps, as in train_tinystories.py
                muon_->params().momentum = 0.85 + 0.12 * std::min(1.0, steps_ / 400.0);
                muon_->step(enc, scale);
            }
        } else {
            NanoChat& m = *nano_;
            enc.upload(m.tokens, 0, x);
            enc.upload(m.targets, 0, y);
            m.forward(enc);
            m.backward(enc);
            m.adamw(enc, scale);
            // momentum warms up from 0.85 to 0.95 over 300 steps, as in nanochat's base_train.py
            muon_->params().momentum = 0.85 + 0.10 * std::min(1.0, steps_ / 300.0);
            muon_->step(enc, scale);
        }
        ++steps_;
    }

    void eval(Encoder& enc, std::span<const int32_t> x, std::span<const int32_t> y) {
        if (gpt2_) {
            enc.upload(gpt2_->tokens, 0, x);
            enc.upload(gpt2_->targets, 0, y);
            gpt2_->forward(enc);
        } else {
            enc.upload(nano_->tokens, 0, x);
            enc.upload(nano_->targets, 0, y);
            nano_->forward(enc);
        }
    }

    // The mean loss of the last forward pass, after waiting for it.
    float loss() { return gpt2_ ? gpt2_->loss() : nano_->loss(); }

    // The probabilities of the token after ctx (at most T tokens), from a batch-1 model that shares the parameters.
    std::vector<float> next_probs(std::span<const int32_t> ctx) {
        uint32_t V = o_.V, T = o_.T;
        if (!row_.get()) {
            row_ = dev_.buffer(V);
            if (gpt2_) {
                gpt2_sampler_ = std::make_unique<GPT2>(dev_, gcfg_, 1, T, gpt2_->p, o_.mm);
            } else {
                nano_sampler_ = std::make_unique<NanoChat>(dev_, ncfg_, 1, T, nano_->p, o_.mm);
            }
        }
        std::vector<int32_t> tok(T, 0);
        std::copy(ctx.begin(), ctx.end(), tok.begin());
        size_t t = ctx.size() - 1;
        dev_.run([&](Encoder& enc) {
            eval_sampler(enc, tok);
            enc.copy(row_, 0, gpt2_ ? gpt2_sampler_->a["probs"] : nano_sampler_->a["probs"], t * V, V);
        });
        return dev_.read(row_);
    }

    [[nodiscard]] size_t n_params() const { return gpt2_ ? gpt2_->n_params() : nano_->n_params(); }
    std::vector<float> params() { return dev_.read(gpt2_ ? gpt2_->p : nano_->p); }
    // Replaces the parameters with saved ones, such as the <name>.bin of an earlier run of the same shape.
    void load(std::span<const float> p) {
        if (p.size() != n_params()) {
            throw std::invalid_argument("expected " + std::to_string(n_params()) + " parameters, got " +
                                        std::to_string(p.size()));
        }
        dev_.upload(gpt2_ ? gpt2_->p : nano_->p, p);
    }

private:
    void eval_sampler(Encoder& enc, std::span<const int32_t> tok) {
        if (gpt2_sampler_) {
            enc.upload(gpt2_sampler_->tokens, 0, tok);
            enc.upload(gpt2_sampler_->targets, 0, tok);
            gpt2_sampler_->forward(enc);
        } else {
            enc.upload(nano_sampler_->tokens, 0, tok);
            enc.upload(nano_sampler_->targets, 0, tok);
            nano_sampler_->forward(enc);
        }
    }

    Device& dev_;
    LMOptions o_;
    GPT2Config gcfg_{};
    NanoChatConfig ncfg_{};
    std::unique_ptr<GPT2> gpt2_, gpt2_sampler_;
    std::unique_ptr<NanoChat> nano_, nano_sampler_;
    std::unique_ptr<Muon> muon_;
    Ranges adam_ranges_;
    int steps_ = 0;
    Buffer row_;
};

}  // namespace examples
