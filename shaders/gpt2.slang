// GPT-2 forward kernels in fp32, following the CPU reference in Karpathy's llm.c (train_gpt2.c).
// All tensors are row-major and live in flat buffers addressed through element offsets.
// Parameters sit in one buffer (p), as in llm.c.

static const float GELU_SCALE = 0.7978845608028654; // sqrt(2 / pi)

// tanh with its argument clamped to [-9, 9], beyond which tanh rounds to +-1 in fp32 anyway. The Metal compiler builds
// with fast math by default, and its tanh returns NaN once the argument is large enough for exp to overflow, which the
// MLP activations of pretrained GPT-2 reach.
float tanh_clamped(float a)
{
    return tanh(clamp(a, -9.0, 9.0));
}

// ---- utilities ----

[shader("compute")]
[numthreads(256, 1, 1)]
void fill(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x, uniform uint off, uniform uint n, uniform float value)
{
    if (tid.x < n)
        x[off + tid.x] = value;
}

// ---- embeddings ----

// out[b,t,:] = wte[token] + wpe[t]
[shader("compute")]
[numthreads(256, 1, 1)]
void encoder_forward(uint3 tid: SV_DispatchThreadID,
                     uniform RWStructuredBuffer<float> out, uniform RWStructuredBuffer<float> p,
                     uniform RWStructuredBuffer<int> tokens, uniform uint wteOff, uniform uint wpeOff,
                     uniform uint BT, uniform uint T, uniform uint C)
{
    uint i = tid.x;
    if (i >= BT * C)
        return;
    uint bt = i / C;
    uint c = i % C;
    uint t = bt % T;
    int tok = tokens[bt];
    out[i] = p[wteOff + tok * C + c] + p[wpeOff + t * C + c];
}

// ---- layernorm ----

// Row kernels below give each row to one 32-lane subgroup, with lane l handling columns l, l + 32, and so on, and
// reduce with wave operations. They assume subgroups of 32 consecutive threads, as on Apple and NVIDIA GPUs.

// Saves the mean and reciprocal standard deviation of each row for the backward pass.
[shader("compute")]
[numthreads(256, 1, 1)]
void layernorm_forward(uint3 tid: SV_DispatchThreadID,
                       uniform RWStructuredBuffer<float> out, uniform uint outOff,
                       uniform RWStructuredBuffer<float> mean, uniform RWStructuredBuffer<float> rstd, uniform uint statOff,
                       uniform RWStructuredBuffer<float> inp, uniform uint inpOff,
                       uniform RWStructuredBuffer<float> p, uniform uint wOff, uniform uint bOff,
                       uniform uint N, uniform uint C)
{
    uint row = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (row >= N)
        return;
    uint base = inpOff + row * C;
    float s = 0.0;
    for (uint i = lane; i < C; i += 32)
        s += inp[base + i];
    float m = WaveActiveSum(s) / float(C);
    float v = 0.0;
    for (uint i = lane; i < C; i += 32)
    {
        float xs = inp[base + i] - m;
        v += xs * xs;
    }
    v = WaveActiveSum(v) / float(C);
    float r = 1.0 / sqrt(v + 1e-5);
    for (uint i = lane; i < C; i += 32)
        out[outOff + row * C + i] = (inp[base + i] - m) * r * p[wOff + i] + p[bOff + i];
    if (lane == 0)
    {
        mean[statOff + row] = m;
        rstd[statOff + row] = r;
    }
}

// ---- linear-layer helpers (the matrix products themselves are in matmul.slang.in) ----

[shader("compute")]
[numthreads(256, 1, 1)]
void bias_add(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> out, uniform uint outOff,
              uniform RWStructuredBuffer<float> p, uniform uint bOff, uniform uint N, uniform uint OC)
{
    uint i = tid.x;
    if (i < N * OC)
        out[outOff + i] += p[bOff + i % OC];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void gelu_forward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> out, uniform uint outOff,
                  uniform RWStructuredBuffer<float> inp, uniform uint inpOff, uniform uint n)
{
    uint i = tid.x;
    if (i >= n)
        return;
    float x = inp[inpOff + i];
    float cube = 0.044715 * x * x * x;
    out[outOff + i] = 0.5 * x * (1.0 + tanh_clamped(GELU_SCALE * (x + cube)));
}

// ---- residual ----

[shader("compute")]
[numthreads(256, 1, 1)]
void residual_forward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> out, uniform uint outOff,
                      uniform RWStructuredBuffer<float> a, uniform uint aOff,
                      uniform RWStructuredBuffer<float> b, uniform uint bOff, uniform uint n)
{
    uint i = tid.x;
    if (i < n)
        out[outOff + i] = a[aOff + i] + b[bOff + i];
}

// ---- causal self-attention, with qkv laid out as (B, T, 3C) and att as (B, NH, T, T) ----

// The two products of attention (S = Q K^T and Y = P V) run as batched matrix products, one per (batch, head) pair,
// through matmul.slang.in or matmul_coop.slang.in. The kernel here does the causal softmax on the T x T score rows,
// one 32-lane subgroup per row.

// P = softmax(scale * S) over t2 <= t1 of each row, in place, with zeros above the diagonal
[shader("compute")]
[numthreads(256, 1, 1)]
void attention_softmax(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> att, uniform uint attOff,
                       uniform uint rows, uniform uint T, uniform float scale)
{
    uint r = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (r >= rows)
        return;
    uint t1 = r % T;
    uint base = attOff + r * T;
    float mx = -1e30;
    for (uint t2 = lane; t2 <= t1; t2 += 32)
        mx = max(mx, scale * att[base + t2]);
    mx = WaveActiveMax(mx);
    float sum = 0.0;
    for (uint t2 = lane; t2 <= t1; t2 += 32)
        sum += exp(scale * att[base + t2] - mx);
    float inv = 1.0 / WaveActiveSum(sum);
    for (uint t2 = lane; t2 < T; t2 += 32)
        att[base + t2] = t2 <= t1 ? exp(scale * att[base + t2] - mx) * inv : 0.0;
}

// ---- output softmax and cross-entropy ----

// probs = softmax(logits) over the first Vr entries of each row, with zeros in the padding up to V, and
// losses[row] = -log probs[target], one 32-lane subgroup per row
[shader("compute")]
[numthreads(256, 1, 1)]
void softmax_crossentropy_forward(uint3 tid: SV_DispatchThreadID,
                                  uniform RWStructuredBuffer<float> probs, uniform RWStructuredBuffer<float> logits,
                                  uniform RWStructuredBuffer<float> losses, uniform RWStructuredBuffer<int> targets,
                                  uniform uint BT, uniform uint V, uniform uint Vr)
{
    uint r = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (r >= BT)
        return;
    uint base = r * V;
    float mx = -1e30;
    for (uint v = lane; v < Vr; v += 32)
        mx = max(mx, logits[base + v]);
    mx = WaveActiveMax(mx);
    float sum = 0.0;
    for (uint v = lane; v < Vr; v += 32)
        sum += exp(logits[base + v] - mx);
    sum = WaveActiveSum(sum);
    float inv = 1.0 / sum;
    for (uint v = lane; v < V; v += 32)
        probs[base + v] = v < Vr ? exp(logits[base + v] - mx) * inv : 0.0;
    if (lane == 0)
        losses[r] = log(sum) + mx - logits[base + targets[r]];
}