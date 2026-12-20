// The matrix product C = A B written the plain way, for row-major A (M x K) and B (K x N). One thread computes one
// element of C, as the dot product of a row of A with a column of B, and reads both from device memory.

[shader("compute")]
[numthreads(16, 16, 1)]
void matmul_naive(uint3 tid: SV_DispatchThreadID,
                  uniform RWStructuredBuffer<float> A, uniform RWStructuredBuffer<float> B,
                  uniform RWStructuredBuffer<float> C, uniform uint M, uniform uint N, uniform uint K)
{
    uint row = tid.y;
    uint col = tid.x;
    if (row >= M || col >= N)
        return;
    float acc = 0.0;
    for (uint k = 0; k < K; k++)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}
