// Muon as nanochat runs it (nanochat/optim.py at commit 92d63d4), for a stack of L weight matrices of r x c each.
// One step is Nesterov momentum, MuonEq row equilibration, normalization, five Polar Express iterations made of
// matrix products (dispatched from Python), Muon+ renormalization, NorMuon variance reduction along the larger
// dimension and a cautious weight-decay update. The kernels below are the parts other than the matrix products, and
// they work at four levels, per element, per row or column, per matrix and per stack.
//
// The hierarchical settings of muon.py add two kernels for Polar Express on T x T tiles of the matrices, and run the
// NorMuon second moment over segments of a row, which reuses row_sumsq and normuon_scales with a segment in place of
// a row. All kernels that reduce with WaveActiveSum assume subgroups of 32 lanes, as on Apple and NVIDIA GPUs.

// m = lerp(m, g, 1 - mu) and x = lerp(g, m, mu), the Nesterov form of nanochat
[shader("compute")]
[numthreads(256, 1, 1)]
void muon_momentum(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> g, uniform uint gOff,
                   uniform RWStructuredBuffer<float> m, uniform RWStructuredBuffer<float> x, uniform uint n,
                   uniform float mu)
{
    uint i = tid.x;
    if (i >= n)
        return;
    float gi = g[gOff + i];
    float mi = m[i] + (1.0 - mu) * (gi - m[i]);
    m[i] = mi;
    x[i] = gi + mu * (mi - gi);
}

// out[row] = the sum of squares of a row of c values, one 32-lane subgroup per row
[shader("compute")]
[numthreads(256, 1, 1)]
void row_sumsq(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
               uniform RWStructuredBuffer<float> out, uniform uint rows, uniform uint c)
{
    uint row = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (row >= rows)
        return;
    float s = 0.0;
    for (uint k = lane; k < c; k += 32)
    {
        float v = x[row * c + k];
        s += v * v;
    }
    s = WaveActiveSum(s);
    if (lane == 0)
        out[row] = s;
}

// out[l, j] = the sum of squares of column j of matrix l, one thread per column
[shader("compute")]
[numthreads(256, 1, 1)]
void col_sumsq(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
               uniform RWStructuredBuffer<float> out, uniform uint L, uniform uint r, uniform uint c)
{
    uint i = tid.x;
    if (i >= L * c)
        return;
    uint l = i / c;
    uint j = i % c;
    float s = 0.0;
    for (uint k = 0; k < r; k++)
    {
        float v = x[(l * r + k) * c + j];
        s += v * v;
    }
    out[i] = s;
}

// MuonEq and the normalization before the polar iteration, one subgroup per matrix. Row i is scaled to the mean row
// norm F / sqrt(r) and the matrix then divided by 1.01 times its new norm plus 1e-6, which gives one factor per row.
[shader("compute")]
[numthreads(256, 1, 1)]
void muoneq_scales(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> rowss,
                   uniform RWStructuredBuffer<float> scale, uniform uint L, uniform uint r)
{
    uint l = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (l >= L)
        return;
    float f2 = 0.0;
    for (uint i = lane; i < r; i += 32)
        f2 += rowss[l * r + i];
    float target = sqrt(WaveActiveSum(f2)) / sqrt(float(r));
    float e2 = 0.0;
    for (uint i = lane; i < r; i += 32)
    {
        float norm = sqrt(rowss[l * r + i]);
        float s = target / max(norm, 1e-6);
        e2 += norm * s * norm * s;
    }
    float inv = 1.0 / (sqrt(WaveActiveSum(e2)) * 1.01 + 1e-6);
    for (uint i = lane; i < r; i += 32)
        scale[l * r + i] = target / max(sqrt(rowss[l * r + i]), 1e-6) * inv;
}

// x[row, :] *= scale[row]
[shader("compute")]
[numthreads(256, 1, 1)]
void scale_rows(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
                uniform RWStructuredBuffer<float> scale, uniform uint rows, uniform uint c)
{
    uint i = tid.x;
    if (i < rows * c)
        x[i] *= scale[i / c];
}

// The polynomial of one Polar Express iteration, P = a I + b A + c A^2, for L square matrices of s x s
[shader("compute")]
[numthreads(256, 1, 1)]
void polar_poly(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> P,
                uniform RWStructuredBuffer<float> A, uniform RWStructuredBuffer<float> A2, uniform uint L,
                uniform uint s, uniform float a, uniform float b, uniform float c)
{
    uint i = tid.x;
    if (i >= L * s * s)
        return;
    uint k = i % (s * s);
    P[i] = (k / s == k % s ? a : 0.0) + b * A[i] + c * A2[i];
}

// Muon+ (or the spectral scale of tiled steps) and NorMuon, one subgroup per matrix. stats holds the sums of squares along the reduced dimension (n entries
// per matrix, rows when r >= c and columns otherwise, each a sum over `size` values). The matrix is renormalized to
// sqrt(min(r, c)), the second moment v of the n entries is updated, and the factor of each entry, renormalization
// included, goes to scale.
[shader("compute")]
[numthreads(256, 1, 1)]
void normuon_scales(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> stats,
                    uniform RWStructuredBuffer<float> v, uniform RWStructuredBuffer<float> scale, uniform uint L,
                    uniform uint n, uniform uint size, uniform float targetNorm, uniform float beta2,
                    uniform RWStructuredBuffer<float> spec, uniform uint bySpec)
{
    uint l = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (l >= L)
        return;
    float f2 = 0.0;
    for (uint i = lane; i < n; i += 32)
        f2 += stats[l * n + i];
    float frob = sqrt(WaveActiveSum(f2));
    // Muon+ scales the matrix to the Frobenius norm targetNorm, and the spectral setting of tiled steps (bySpec = 1)
    // scales it to unit spectral norm, from the estimate of power_step in spec
    float k = bySpec == 1 ? 1.0 / max(spec[l], 1e-6) : targetNorm / max(frob, 1e-6);
    float vn2 = 0.0;
    float sc2 = 0.0;
    for (uint i = lane; i < n; i += 32)
    {
        float vmean = stats[l * n + i] * k * k / float(size);
        float vi = v[l * n + i] + (1.0 - beta2) * (vmean - v[l * n + i]);
        v[l * n + i] = vi;
        float step = rsqrt(max(vi, 1e-10));
        vn2 += vmean * float(size);
        sc2 += vmean * float(size) * step * step;
    }
    float ratio = sqrt(WaveActiveSum(vn2)) / max(sqrt(WaveActiveSum(sc2)), 1e-10);
    for (uint i = lane; i < n; i += 32)
        scale[l * n + i] = k * rsqrt(max(v[l * n + i], 1e-10)) * ratio;
}

// p -= lr g + lr wd p [g p >= 0], with g = x times the factor of its segment of seg consecutive values in a row
// (byRow = 1, where seg = c gives one factor per row) or of its column (byRow = 0)
[shader("compute")]
[numthreads(256, 1, 1)]
void muon_update(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> p, uniform uint pOff,
                 uniform RWStructuredBuffer<float> x, uniform RWStructuredBuffer<float> scale, uniform uint L,
                 uniform uint r, uniform uint c, uniform uint byRow, uniform uint seg, uniform float lr,
                 uniform float wd)
{
    uint i = tid.x;
    if (i >= L * r * c)
        return;
    uint l = i / (r * c);
    uint k = i % (r * c);
    float g = x[i] * (byRow == 1 ? scale[i / seg] : scale[l * c + k % c]);
    float pi = p[pOff + i];
    float mask = g * pi >= 0.0 ? 1.0 : 0.0;
    p[pOff + i] = pi - lr * g - lr * wd * pi * mask;
}

// out[t] = the sum of squares of tile t, where T x T tiles split each matrix of c columns and are numbered along rows
// of tiles through the whole stack, one subgroup per tile
[shader("compute")]
[numthreads(256, 1, 1)]
void tile_sumsq(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
                uniform RWStructuredBuffer<float> out, uniform uint tiles, uniform uint T, uniform uint c)
{
    uint t = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (t >= tiles)
        return;
    uint per = c / T;
    uint base = (t / per) * T * c + (t % per) * T;
    float s = 0.0;
    for (uint e = lane; e < T * T; e += 32)
    {
        float v = x[base + (e / T) * c + e % T];
        s += v * v;
    }
    s = WaveActiveSum(s);
    if (lane == 0)
        out[t] = s;
}

// x /= 1.01 times the norm of its tile plus 1e-6, the normalization before the polar iteration done per tile
[shader("compute")]
[numthreads(256, 1, 1)]
void tile_scale(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
                uniform RWStructuredBuffer<float> tiless, uniform uint n, uniform uint T, uniform uint c)
{
    uint i = tid.x;
    if (i >= n)
        return;
    uint t = (i / c / T) * (c / T) + (i % c) / T;
    x[i] /= sqrt(tiless[t]) * 1.01 + 1e-6;
}

// The power iteration of the device level, which estimates the largest singular value of each assembled matrix of a
// tiled step from three kernels. y = X v per matrix, one subgroup per row
[shader("compute")]
[numthreads(256, 1, 1)]
void matvec_rows(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
                 uniform RWStructuredBuffer<float> v, uniform RWStructuredBuffer<float> y, uniform uint rows,
                 uniform uint r, uniform uint c)
{
    uint row = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (row >= rows)
        return;
    uint vb = (row / r) * c;
    float s = 0.0;
    for (uint k = lane; k < c; k += 32)
        s += x[row * c + k] * v[vb + k];
    s = WaveActiveSum(s);
    if (lane == 0)
        y[row] = s;
}

// z = X^T y per matrix, one thread per column
[shader("compute")]
[numthreads(256, 1, 1)]
void matvec_cols(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
                 uniform RWStructuredBuffer<float> y, uniform RWStructuredBuffer<float> z, uniform uint L,
                 uniform uint r, uniform uint c)
{
    uint i = tid.x;
    if (i >= L * c)
        return;
    uint l = i / c;
    uint j = i % c;
    float s = 0.0;
    for (uint k = 0; k < r; k++)
        s += x[(l * r + k) * c + j] * y[l * r + k];
    z[i] = s;
}

// v = z / |z| and spec = sqrt(|z|) per matrix, the next vector and the estimate of the largest singular value, one
// subgroup per matrix
[shader("compute")]
[numthreads(256, 1, 1)]
void power_step(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> z,
                uniform RWStructuredBuffer<float> v, uniform RWStructuredBuffer<float> spec, uniform uint L,
                uniform uint c)
{
    uint l = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (l >= L)
        return;
    float s2 = 0.0;
    for (uint k = lane; k < c; k += 32)
        s2 += z[l * c + k] * z[l * c + k];
    float nz = sqrt(WaveActiveSum(s2));
    for (uint k = lane; k < c; k += 32)
        v[l * c + k] = z[l * c + k] / max(nz, 1e-30);
    if (lane == 0)
        spec[l] = sqrt(nz);
}
