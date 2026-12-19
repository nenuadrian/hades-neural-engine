// Kernels of the world-model loop, namely a 2D particle world, its renderer, the gather of training windows from a
// ring buffer of recent frames, and the input and loss pieces of a transformer that predicts frame patches. The
// transformer blocks come from spike/kernels/gpt2.slang.
//
// A frame is 64 x 64 pixels stored patch-major, as 64 patches of 8 x 8 pixels, which makes a frame 64 tokens of 64
// values and a window of K frames K * 64 tokens.

static const uint W = 64;
static const uint PATCH = 8;
static const uint FRAME = W * W;

// One step of balls under gravity (gx, gy) in pixels per frame squared, with elastic bounces off the walls. The state
// holds x, y, vx and vy per ball.
[shader("compute")]
[numthreads(64, 1, 1)]
void sim_step(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> balls, uniform uint n,
              uniform float gx, uniform float gy, uniform float radius, uniform float vmax)
{
    uint i = tid.x;
    if (i >= n)
        return;
    float2 p = float2(balls[4 * i], balls[4 * i + 1]);
    float2 v = float2(balls[4 * i + 2], balls[4 * i + 3]) + float2(gx, gy);
    v = clamp(v, -vmax, vmax);
    p += v;
    float lo = radius;
    float hi = float(W) - radius;
    if (p.x < lo) { p.x = 2.0 * lo - p.x; v.x = -v.x; }
    if (p.x > hi) { p.x = 2.0 * hi - p.x; v.x = -v.x; }
    if (p.y < lo) { p.y = 2.0 * lo - p.y; v.y = -v.y; }
    if (p.y > hi) { p.y = 2.0 * hi - p.y; v.y = -v.y; }
    balls[4 * i] = p.x;
    balls[4 * i + 1] = p.y;
    balls[4 * i + 2] = v.x;
    balls[4 * i + 3] = v.y;
}

// Draws the balls as antialiased discs into one frame of the ring buffer, in patch-major order
[shader("compute")]
[numthreads(256, 1, 1)]
void render(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> ring, uniform uint frameOff,
            uniform RWStructuredBuffer<float> balls, uniform uint n, uniform float radius)
{
    uint i = tid.x;
    if (i >= FRAME)
        return;
    uint patch = i / (PATCH * PATCH);
    uint k = i % (PATCH * PATCH);
    float2 c = float2(float((patch % (W / PATCH)) * PATCH + k % PATCH) + 0.5,
                      float((patch / (W / PATCH)) * PATCH + k / PATCH) + 0.5);
    float v = 0.0;
    for (uint b = 0; b < n; b++)
        v = max(v, clamp(radius + 0.5 - length(c - float2(balls[4 * b], balls[4 * b + 1])), 0.0, 1.0));
    ring[frameOff + i] = v;
}

// inp[b] holds frames starts[b] .. starts[b] + K - 1 and target[b] the frames one later, both (K * 64 tokens, 64),
// from a ring buffer of R frames indexed by the absolute frame number modulo R
[shader("compute")]
[numthreads(256, 1, 1)]
void gather(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> inp,
            uniform RWStructuredBuffer<float> target, uniform RWStructuredBuffer<float> ring,
            uniform RWStructuredBuffer<int> starts, uniform uint R, uniform uint B, uniform uint K)
{
    uint i = tid.x;
    uint per = K * FRAME;
    if (i >= B * per)
        return;
    uint b = i / per;
    uint j = i % per;
    uint f = uint(starts[b]) + j / FRAME;
    uint rest = j % FRAME;
    inp[i] = ring[(f % R) * FRAME + rest];
    target[i] = ring[((f + 1) % R) * FRAME + rest];
}

// x[b, t] += wpe[t], the learned position of each token in the window
[shader("compute")]
[numthreads(256, 1, 1)]
void add_positions(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x,
                   uniform RWStructuredBuffer<float> p, uniform uint wpeOff, uniform uint BT, uniform uint T,
                   uniform uint C)
{
    uint i = tid.x;
    if (i >= BT * C)
        return;
    x[i] += p[wpeOff + ((i / C) % T) * C + i % C];
}

// dwpe[t] += the sum over the batch of dout[b, t], one thread per (t, c) and without atomics
[shader("compute")]
[numthreads(256, 1, 1)]
void positions_backward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> g,
                        uniform RWStructuredBuffer<float> dout, uniform uint wpeOff, uniform uint B, uniform uint T,
                        uniform uint C)
{
    uint i = tid.x;
    if (i >= T * C)
        return;
    float s = 0.0;
    for (uint b = 0; b < B; b++)
        s += dout[b * T * C + i];
    g[wpeOff + i] += s;
}

// losses[r] = mean over the P values of row r of (pred - target)^2
[shader("compute")]
[numthreads(256, 1, 1)]
void mse_forward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> losses,
                 uniform RWStructuredBuffer<float> pred, uniform RWStructuredBuffer<float> target,
                 uniform uint rows, uniform uint P)
{
    uint r = tid.x;
    if (r >= rows)
        return;
    float s = 0.0;
    for (uint k = 0; k < P; k++)
    {
        float d = pred[r * P + k] - target[r * P + k];
        s += d * d;
    }
    losses[r] = s / float(P);
}

// dpred = scale * (pred - target), with scale = 2 / (P * rows) for the mean of the row losses
[shader("compute")]
[numthreads(256, 1, 1)]
void mse_backward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> dpred,
                  uniform RWStructuredBuffer<float> pred, uniform RWStructuredBuffer<float> target,
                  uniform uint n, uniform float scale)
{
    uint i = tid.x;
    if (i < n)
        dpred[i] = scale * (pred[i] - target[i]);
}
