// Times the matrix products of hne_shaders on two square matrices of random numbers and checks the results against
// the CPU. The naive kernel beside this file gives each element of C to one thread, the tiled product stages tiles of
// A and B in workgroup memory, the coop product runs on 8 x 8 cooperative matrices (the matrix units of Apple GPUs
// through Metal), and the mixed product rounds A and B to bf16 for the tensor cores of NVIDIA GPUs.
//
//   matmul_bench --device metal --n 2048 --kinds naive,tiled,coop

#include "../common/args.hpp"

#include <hne/shaders/device.hpp>
#include <hne/shaders/matmul.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace hne::shaders;

int main(int argc, char** argv) {
    examples::Args args(argc, argv);
    Backend backend = backend_from_string(args.str("device", to_string(default_backend())));
    uint32_t n = static_cast<uint32_t>(args.integer("n", 2048));
    int reps = args.integer("reps", 10);
    std::string kinds = args.str("kinds", backend == Backend::Metal ? "naive,tiled,coop" : "naive,tiled,mixed");
    args.check_unused();

    // The search paths of the device start with the kernels of hne_shaders and add this folder, for naive.slang.
    Device dev(backend, {MATMUL_DIR});
    std::printf("%u x %u matrices on %s through %s\n", n, n, dev.adapter_name().c_str(), to_string(backend).c_str());

    std::mt19937 gen(0);
    std::normal_distribution<float> normal;
    std::vector<float> a(size_t{n} * n), b(size_t{n} * n);
    for (auto& x : a) x = normal(gen);
    for (auto& x : b) x = normal(gen);
    Buffer A = dev.buffer(a), B = dev.buffer(b), C = dev.buffer(size_t{n} * n);

    std::stringstream list(kinds);
    for (std::string kind; std::getline(list, kind, ',');) {
        std::function<void(Encoder&)> product;
        std::unique_ptr<MatMul> mm;
        if (kind == "naive") {
            Kernel k = dev.kernel("naive", "matmul_naive");
            product = [&, k](Encoder& enc) {
                k.dispatch(enc, {n, n, 1}, {{"A", A}, {"B", B}, {"C", C}, {"M", n}, {"N", n}, {"K", n}});
            };
        } else {
            mm = make_matmul(dev, matmul_kind_from_string(kind), true, true);
            product = [&](Encoder& enc) { (*mm)(enc, A, B, C, n, n, n, {n, 1}, {n, 1}); };
        }

        // C starts at zero for each product, which keeps one product from passing the check with the result of
        // another. The first run compiles the kernel, and the timed runs after it measure the GPU alone.
        dev.upload(C, std::vector<float>(size_t{n} * n, 0.0f));
        dev.run(product);
        dev.wait();
        std::vector<double> ms;
        for (int r = 0; r < reps; ++r) {
            Encoder enc = dev.timed_encoder();
            product(enc);
            ms.push_back(dev.gpu_ms(dev.submit(enc)));
        }
        std::sort(ms.begin(), ms.end());
        double median = ms[ms.size() / 2];
        double gflops = 2.0 * n * n * n / (median * 1e-3) / 1e9;

        // 256 elements of C against the CPU in double, with the error relative to the typical size of an element.
        std::vector<float> c = dev.read(C);
        std::mt19937 pick(1);
        double worst = 0.0, sq = 0.0;
        for (int s = 0; s < 256; ++s) {
            size_t i = pick() % n, j = pick() % n;
            double ref = 0.0;
            for (size_t k = 0; k < n; ++k) ref += double(a[i * n + k]) * b[k * n + j];
            worst = std::max(worst, std::abs(c[i * n + j] - ref));
            sq += ref * ref;
        }
        double err = worst / std::sqrt(sq / 256);
        std::printf("%-6s %9.2f ms  %8.0f GFLOP/s  error %.1e\n", kind.c_str(), median, gflops, err);
    }
    return 0;
}
