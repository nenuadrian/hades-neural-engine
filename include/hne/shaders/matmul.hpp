#pragma once

#include <hne/shaders/device.hpp>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

namespace hne::shaders {

// The matrix product kernels. Tiled is a 64 x 64 fp32 tile product that runs everywhere, and Coop runs fp32 on 8 x 8
// cooperative matrices (Metal's simdgroup matrices on Apple GPUs).
enum class MatMulKind { Tiled, Coop };

MatMulKind matmul_kind_from_string(const std::string& name);
std::string to_string(MatMulKind kind);

// (row, column) strides of an operand: element (i, j) sits at offset + i * stride[0] + j * stride[1].
using Strides = std::array<uint32_t, 2>;

// count products, the z-th starting at (z / inner) * outer + (z % inner) * inner_stride in each operand, which
// addresses one (batch, head) pair of attention, or one matrix of a stack, without copies.
struct Batch {
    uint32_t count = 1;
    uint32_t inner = 1;
    std::array<uint32_t, 2> a{0, 0};  // (outer, inner) strides of A
    std::array<uint32_t, 2> b{0, 0};
    std::array<uint32_t, 2> c{0, 0};
};

struct GemmOptions {
    float alpha = 1.0f;
    float beta = 0.0f;
    std::array<uint32_t, 3> offs{0, 0, 0};  // element offsets of A, B and C
    uint32_t ldc = 0;                       // row stride of C, 0 for N
    Batch batch{};
    // 1 skips output tiles above the diagonal, 2 stops the K loop at the diagonal for a lower-triangular A, and 3
    // starts it at the diagonal for an upper-triangular A.
    uint32_t causal = 0;
};

// C = alpha * A B + beta * C for an M x K matrix A and a K x N matrix B, read through strides, which covers the
// NN, NT and TN layouts of a linear layer and of attention. A MatMul is compiled for one layout: whether K is the
// contiguous dimension of A, and whether N is the contiguous dimension of B.
class MatMul {
public:
    virtual ~MatMul() = default;
    virtual void operator()(Encoder& enc, const Buffer& A, const Buffer& B, const Buffer& C, uint32_t M, uint32_t N,
                            uint32_t K, Strides sA, Strides sB, const GemmOptions& o = {}) = 0;
};

struct Tile {
    uint32_t BM = 64, BN = 64, BK = 16, TM = 4, TN = 8;  // the fastest tile on the Apple M4 Pro
};

class TiledMatMul : public MatMul {
public:
    TiledMatMul(Device& dev, bool a_k_contig, bool b_n_contig, Tile tile = {});
    void operator()(Encoder& enc, const Buffer& A, const Buffer& B, const Buffer& C, uint32_t M, uint32_t N,
                    uint32_t K, Strides sA, Strides sB, const GemmOptions& o = {}) override;

private:
    Tile t_;
    Kernel kernel_;
};

// Needs M and N to be multiples of 32 and K a multiple of 8, with alpha 1 and beta 0 or 1. MoltenVK does not expose
// cooperative matrices, which leaves this product to the Metal device on a Mac.
class CoopMatMul : public MatMul {
public:
    CoopMatMul(Device& dev, bool a_k_contig, bool b_n_contig);
    void operator()(Encoder& enc, const Buffer& A, const Buffer& B, const Buffer& C, uint32_t M, uint32_t N,
                    uint32_t K, Strides sA, Strides sB, const GemmOptions& o = {}) override;

private:
    Kernel kernel(uint32_t WM, uint32_t WN);
    Device& dev_;
    int a_col_, b_col_;
    std::map<std::pair<uint32_t, uint32_t>, Kernel> kernels_;
};

std::unique_ptr<MatMul> make_matmul(Device& dev, MatMulKind kind, bool a_k_contig, bool b_n_contig);

}  // namespace hne::shaders
