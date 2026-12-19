// Tests of hne_shaders. The file formats and the random number generator are checked on the CPU, and the kernels on
// the default backend of the platform (Metal on Apple, Vulkan elsewhere). The GPU tests skip themselves when no
// device can be created, or when HNE_SHADERS_TEST_BACKEND is "none", and HNE_SHADERS_TEST_BACKEND=cuda (or metal,
// vulkan) picks another backend.

#include <hne/shaders/data.hpp>
#include <hne/shaders/device.hpp>
#include <hne/shaders/gpt2.hpp>
#include <hne/shaders/matmul.hpp>
#include <hne/shaders/muon.hpp>
#include <hne/shaders/nanochat.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>

using namespace hne::shaders;

namespace {

// One device for all GPU tests, or null when there is none.
Device* test_device() {
    static std::unique_ptr<Device> dev = []() -> std::unique_ptr<Device> {
        const char* env = std::getenv("HNE_SHADERS_TEST_BACKEND");
        std::string name = env ? env : to_string(default_backend());
        if (name == "none") return nullptr;
        try {
            return std::make_unique<Device>(backend_from_string(name));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "no %s device: %s\n", name.c_str(), e.what());
            return nullptr;
        }
    }();
    return dev.get();
}

#define REQUIRE_DEVICE(dev)       \
    Device* dev = test_device();  \
    if (!(dev)) GTEST_SKIP() << "no GPU device for hne_shaders";

std::vector<float> random_vector(size_t n, Rng& rng, double scale = 1.0) {
    std::vector<float> x(n);
    for (auto& v : x) v = static_cast<float>(rng.normal() * scale);
    return x;
}

std::vector<int32_t> random_tokens(size_t n, uint32_t vocab, Rng& rng) {
    std::vector<int32_t> x(n);
    for (auto& v : x) v = static_cast<int32_t>(rng.below(vocab));
    return x;
}

std::filesystem::path temp_file(const std::string& name) {
    return std::filesystem::temp_directory_path() / ("hne_shaders_test_" + name);
}

}  // namespace

// ── CPU ──────────────────────────────────────────────────────────────

TEST(ShadersData, RngIsDeterministic) {
    Rng a(42), b(42);
    for (int i = 0; i < 100; ++i) EXPECT_EQ(a.next(), b.next());
    Rng r(7);
    double sum = 0.0, sq = 0.0;
    const int n = 20000;
    for (int i = 0; i < n; ++i) {
        double z = r.normal();
        sum += z;
        sq += z * z;
    }
    EXPECT_NEAR(sum / n, 0.0, 0.03);
    EXPECT_NEAR(sq / n, 1.0, 0.05);
    for (int i = 0; i < 1000; ++i) EXPECT_LT(r.below(17), 17u);
}

TEST(ShadersData, TokenFileWindows) {
    auto path = temp_file("tokens.bin");
    {
        std::vector<int32_t> header(256, 0);
        header[0] = 20240520;
        header[1] = 1;
        header[2] = 1000;
        std::vector<uint16_t> tokens(1000);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<uint16_t>(i);
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(header.data()), 1024);
        f.write(reinterpret_cast<const char*>(tokens.data()), 2000);
    }
    TokenFile file(path.string());
    EXPECT_EQ(file.size(), 1000u);
    std::vector<int32_t> x, y;
    file.window(100, 2, 8, x, y);
    ASSERT_EQ(x.size(), 16u);
    EXPECT_EQ(x[0], 100);
    EXPECT_EQ(y[0], 101);
    EXPECT_EQ(x[8], 108);
    EXPECT_EQ(y[15], 116);
    Rng rng(1);
    file.sample(rng, 4, 16, x, y);
    for (size_t i = 0; i < x.size(); ++i) EXPECT_EQ(y[i], x[i] + 1);
    std::filesystem::remove(path);
}

TEST(ShadersData, TokenizerDecodesAndEncodes) {
    auto path = temp_file("tokenizer.bin");
    std::vector<std::string> vocab = {"a", "b", "ab", " ", "<|endoftext|>"};
    {
        std::vector<int32_t> header(256, 0);
        header[0] = 20240328;
        header[1] = 2;
        header[2] = static_cast<int32_t>(vocab.size());
        header[3] = 4;
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(header.data()), 1024);
        for (const auto& t : vocab) {
            auto n = static_cast<unsigned char>(t.size());
            f.write(reinterpret_cast<const char*>(&n), 1);
            f.write(t.data(), static_cast<std::streamsize>(t.size()));
        }
    }
    Tokenizer tok(path.string());
    EXPECT_EQ(tok.eot(), 4);
    std::vector<int32_t> ids = tok.encode_greedy("ab ba");
    EXPECT_EQ(ids, (std::vector<int32_t>{2, 3, 1, 0}));
    EXPECT_EQ(tok.decode(ids), "ab ba");
    std::filesystem::remove(path);
}

// ── GPU ──────────────────────────────────────────────────────────────

TEST(Shaders, FillKernel) {
    REQUIRE_DEVICE(dev);
    Buffer b = dev->buffer(1000);
    Kernel fill = dev->kernel("gpt2", "fill");
    dev->run([&](Encoder& enc) { fill.dispatch(enc, 500, {{"x", b}, {"off", 100}, {"n", 500}, {"value", 2.5}}); });
    auto x = dev->read(b);
    EXPECT_EQ(x[99], 0.0f);
    EXPECT_EQ(x[100], 2.5f);
    EXPECT_EQ(x[599], 2.5f);
    EXPECT_EQ(x[600], 0.0f);
}

TEST(Shaders, MatMulMatchesCpu) {
    REQUIRE_DEVICE(dev);
    const uint32_t M = 70, N = 90, K = 50;  // not multiples of the tiles
    Rng rng(3);
    auto A = random_vector(size_t{M} * K, rng), B = random_vector(size_t{N} * K, rng);
    Buffer a = dev->buffer(A), b = dev->buffer(B), c = dev->buffer(size_t{M} * N);
    // C = A B^T with B stored as N x K, the product of a linear layer
    auto mm = make_matmul(*dev, MatMulKind::Tiled, true, false);
    dev->run([&](Encoder& enc) { (*mm)(enc, a, b, c, M, N, K, {K, 1}, {1, K}); });
    auto C = dev->read(c);
    double worst = 0.0;
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t j = 0; j < N; ++j) {
            double ref = 0.0;
            for (uint32_t k = 0; k < K; ++k) ref += double{A[i * K + k]} * B[j * K + k];
            worst = std::max(worst, std::abs(ref - C[size_t{i} * N + j]));
        }
    }
    EXPECT_LT(worst, 1e-4);
}

TEST(Shaders, TimedEncoder) {
    REQUIRE_DEVICE(dev);
    const uint32_t n = 1 << 20;
    Buffer b = dev->buffer(n);
    Kernel fill = dev->kernel("gpt2", "fill");
    Encoder enc = dev->timed_encoder();
    fill.dispatch(enc, n, {{"x", b}, {"off", 0}, {"n", n}, {"value", 1.0f}});
    double ms = dev->gpu_ms(dev->submit(enc));
    EXPECT_TRUE(ms >= 0.0 || ms == -1.0);
    EXPECT_EQ(dev->read(b, 1, n - 1)[0], 1.0f);
}

TEST(Shaders, GPT2LearnsOneBatch) {
    REQUIRE_DEVICE(dev);
    GPT2Config cfg{256, 32, 2, 2, 64, 0};
    const uint32_t B = 4, T = 32;
    Rng rng(5);
    GPT2 model(*dev, cfg, B, T, gpt2_init(cfg, 1));
    model.set_batch(random_tokens(B * T, 256, rng), random_tokens(B * T, 256, rng));
    std::vector<float> losses;
    for (int i = 0; i < 30; ++i) {
        model.train_step({3e-3, 0.9, 0.95, 1e-8, 0.0});
        losses.push_back(model.loss());
    }
    // small initial weights give nearly uniform predictions over the 256 tokens
    EXPECT_NEAR(losses.front(), std::log(256.0), 0.05);
    EXPECT_LT(losses.back(), losses.front() - 1.0);
}

TEST(Shaders, NanoChatWithMuonLearnsOneBatch) {
    REQUIRE_DEVICE(dev);
    NanoChatConfig cfg;
    cfg.V = 256;
    cfg.Vreal = 250;
    cfg.maxT = 32;
    cfg.L = 2;
    cfg.NH = 2;
    cfg.C = 64;
    const uint32_t B = 4, T = 32;
    Rng rng(6);
    NanoChat model(*dev, cfg, B, T, nanochat_init(cfg, 1));
    Muon muon(*dev, model.p, model.g, *model.mm_nt, *model.mm_nn, *model.mm_tn, model.muon_groups());
    model.set_batch(random_tokens(B * T, 250, rng), random_tokens(B * T, 250, rng));
    std::vector<float> losses;
    for (int i = 0; i < 30; ++i) {
        dev->run([&](Encoder& enc) {
            model.forward(enc);
            model.backward(enc);
            model.adamw(enc);
            muon.step(enc);
        });
        losses.push_back(model.loss());
    }
    // the lm_head starts at a standard deviation of 0.001, which gives nearly uniform predictions
    EXPECT_NEAR(losses.front(), std::log(250.0), 0.01);
    EXPECT_LT(losses.back(), losses.front() - 1.0);
    for (float l : losses) EXPECT_TRUE(std::isfinite(l));
}
