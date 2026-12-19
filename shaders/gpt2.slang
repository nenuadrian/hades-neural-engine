// GPT-2 forward and backward kernels in fp32, following the CPU reference in Karpathy's llm.c (train_gpt2.c).
// All tensors are row-major and live in flat buffers addressed through element offsets.
// Parameters sit in one buffer (p), their gradients in another (g), as in llm.c.
// Kernels that add into a gradient say so, and the others overwrite their output.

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

// dwte[token] += dout[b,t], dwpe[t] += dout[b,t], with atomics because tokens and positions repeat
[shader("compute")]
[numthreads(256, 1, 1)]
void encoder_backward(uint3 tid: SV_DispatchThreadID,
                      uniform RWStructuredBuffer<float> g, uniform RWStructuredBuffer<float> dout,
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
    float d = dout[i];
    InterlockedAdd(g[wteOff + tok * C + c], d);
    InterlockedAdd(g[wpeOff + t * C + c], d);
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

// dinp = beta * dinp + (dout * w - mean(dout * w) - norm * mean(dout * w * norm)) * rstd, one subgroup per row
[shader("compute")]
[numthreads(256, 1, 1)]
void layernorm_backward_inp(uint3 tid: SV_DispatchThreadID,
                            uniform RWStructuredBuffer<float> dinp, uniform uint dinpOff, uniform float beta,
                            uniform RWStructuredBuffer<float> dout, uniform uint doutOff,
                            uniform RWStructuredBuffer<float> inp, uniform uint inpOff,
                            uniform RWStructuredBuffer<float> mean, uniform RWStructuredBuffer<float> rstd, uniform uint statOff,
                            uniform RWStructuredBuffer<float> p, uniform uint wOff,
                            uniform uint N, uniform uint C)
{
    uint row = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (row >= N)
        return;
    float m = mean[statOff + row];
    float s = rstd[statOff + row];
    float dnorm_mean = 0.0;
    float dnorm_norm_mean = 0.0;
    for (uint i = lane; i < C; i += 32)
    {
        float norm = (inp[inpOff + row * C + i] - m) * s;
        float dnorm = p[wOff + i] * dout[doutOff + row * C + i];
        dnorm_mean += dnorm;
        dnorm_norm_mean += dnorm * norm;
    }
    dnorm_mean = WaveActiveSum(dnorm_mean) / float(C);
    dnorm_norm_mean = WaveActiveSum(dnorm_norm_mean) / float(C);
    for (uint i = lane; i < C; i += 32)
    {
        float norm = (inp[inpOff + row * C + i] - m) * s;
        float dnorm = p[wOff + i] * dout[doutOff + row * C + i];
        float d = (dnorm - dnorm_mean - norm * dnorm_norm_mean) * s;
        uint j = dinpOff + row * C + i;
        dinp[j] = (beta != 0.0 ? beta * dinp[j] : 0.0) + d;
    }
}

// ---- column sums for weight and bias gradients ----

// Column sums run in two passes, which keeps them deterministic. Thread i sums column i % C over the chunk of rows
// [(i / C) * chunk, (i / C + 1) * chunk) into part[i], and colsum_add then adds the P partial sums of each column into
// the gradient.

// Partial sums of dout * norm and of dout, for the layernorm weight and bias gradients
[shader("compute")]
[numthreads(256, 1, 1)]
void layernorm_params_partial(uint3 tid: SV_DispatchThreadID,
                              uniform RWStructuredBuffer<float> pw, uniform RWStructuredBuffer<float> pb,
                              uniform RWStructuredBuffer<float> dout, uniform uint doutOff,
                              uniform RWStructuredBuffer<float> inp, uniform uint inpOff,
                              uniform RWStructuredBuffer<float> mean, uniform RWStructuredBuffer<float> rstd, uniform uint statOff,
                              uniform uint N, uniform uint C, uniform uint chunk, uniform uint P)
{
    uint i = tid.x;
    if (i >= C * P)
        return;
    uint c = i % C;
    uint r0 = (i / C) * chunk;
    float dw = 0.0;
    float db = 0.0;
    for (uint row = r0; row < min(N, r0 + chunk); row++)
    {
        float norm = (inp[inpOff + row * C + c] - mean[statOff + row]) * rstd[statOff + row];
        float d = dout[doutOff + row * C + c];
        dw += d * norm;
        db += d;
    }
    pw[i] = dw;
    pb[i] = db;
}

// Partial column sums of dout, for a bias gradient
[shader("compute")]
[numthreads(256, 1, 1)]
void bias_partial(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> pb,
                  uniform RWStructuredBuffer<float> dout, uniform uint doutOff,
                  uniform uint N, uniform uint C, uniform uint chunk, uniform uint P)
{
    uint i = tid.x;
    if (i >= C * P)
        return;
    uint c = i % C;
    uint r0 = (i / C) * chunk;
    float s = 0.0;
    for (uint row = r0; row < min(N, r0 + chunk); row++)
        s += dout[doutOff + row * C + c];
    pb[i] = s;
}

// g[off + c] += sum over p of part[p * C + c]
[shader("compute")]
[numthreads(256, 1, 1)]
void colsum_add(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> g, uniform uint off,
                uniform RWStructuredBuffer<float> part, uniform uint C, uniform uint P)
{
    uint c = tid.x;
    if (c >= C)
        return;
    float s = 0.0;
    for (uint q = 0; q < P; q++)
        s += part[q * C + c];
    g[off + c] += s;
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

// dinp = gelu'(inp) * dout, where dinp may be the same storage as dout
[shader("compute")]
[numthreads(256, 1, 1)]
void gelu_backward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> dinp, uniform uint dinpOff,
                   uniform RWStructuredBuffer<float> inp, uniform uint inpOff,
                   uniform RWStructuredBuffer<float> dout, uniform uint doutOff, uniform uint n)
{
    uint i = tid.x;
    if (i >= n)
        return;
    float x = inp[inpOff + i];
    float cube = 0.044715 * x * x * x;
    float a = GELU_SCALE * (x + cube);
    float th = tanh_clamped(a);
    float sech2 = 1.0 - th * th;
    float local = 0.5 * (1.0 + th) + x * 0.5 * sech2 * GELU_SCALE * (1.0 + 3.0 * 0.044715 * x * x);
    dinp[dinpOff + i] = local * dout[doutOff + i];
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

// The four products of attention (S = Q K^T, Y = P V and their gradients) run as batched matrix products, one per
// (batch, head) pair, through matmul.slang.in or matmul_coop.slang.in. The kernels here do the causal softmax and its
// backward on the T x T score rows, one 32-lane subgroup per row.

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

// datt becomes dS = scale * P * (dP - sum(P * dP)) in place, with zeros above the diagonal
[shader("compute")]
[numthreads(256, 1, 1)]
void attention_backward_softmax(uint3 tid: SV_DispatchThreadID,
                                uniform RWStructuredBuffer<float> datt, uniform uint dattOff,
                                uniform RWStructuredBuffer<float> att, uniform uint attOff,
                                uniform uint rows, uniform uint T, uniform float scale)
{
    uint r = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (r >= rows)
        return;
    uint t1 = r % T;
    float dot = 0.0;
    for (uint t2 = lane; t2 <= t1; t2 += 32)
        dot += att[attOff + r * T + t2] * datt[dattOff + r * T + t2];
    dot = WaveActiveSum(dot);
    for (uint t2 = lane; t2 < T; t2 += 32)
    {
        uint j = r * T + t2;
        datt[dattOff + j] = t2 <= t1 ? scale * att[attOff + j] * (datt[dattOff + j] - dot) : 0.0;
    }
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

// dlogits = (probs - onehot(target)) * dloss
[shader("compute")]
[numthreads(256, 1, 1)]
void softmax_crossentropy_backward(uint3 tid: SV_DispatchThreadID,
                                   uniform RWStructuredBuffer<float> dlogits, uniform RWStructuredBuffer<float> probs,
                                   uniform RWStructuredBuffer<int> targets, uniform uint BT, uniform uint V, uniform float dloss)
{
    uint i = tid.x;
    if (i >= BT * V)
        return;
    uint r = i / V;
    uint v = i % V;
    float ind = (int(v) == targets[r]) ? 1.0 : 0.0;
    dlogits[i] = (probs[i] - ind) * dloss;
}

// ---- optimizer ----

// AdamW in the PyTorch form, with decoupled weight decay applied before the Adam step
[shader("compute")]
[numthreads(256, 1, 1)]
void adamw(uint3 tid: SV_DispatchThreadID,
           uniform RWStructuredBuffer<float> p, uniform RWStructuredBuffer<float> g,
           uniform RWStructuredBuffer<float> m, uniform RWStructuredBuffer<float> v, uniform uint off,
           uniform uint n, uniform float lr, uniform float beta1, uniform float beta2, uniform float eps,
           uniform float wd, uniform float bc1, uniform float bc2)
{
    if (tid.x >= n)
        return;
    uint i = off + tid.x;
    float grad = g[i];
    float mi = beta1 * m[i] + (1.0 - beta1) * grad;
    float vi = beta2 * v[i] + (1.0 - beta2) * grad * grad;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi / bc1;
    float vhat = vi / bc2;
    p[i] = p[i] * (1.0 - lr * wd) - lr * mhat / (sqrt(vhat) + eps);
}

// AdamW with one second moment per segment of S consecutive parameters (S a multiple of 32), from the mean squared
// gradient of the segment as in Adam-mini, one 32-lane subgroup per segment. vs holds one value per segment, and the
// last segment of a range may be shorter.
[shader("compute")]
[numthreads(256, 1, 1)]
void adamw_seg(uint3 tid: SV_DispatchThreadID,
               uniform RWStructuredBuffer<float> p, uniform RWStructuredBuffer<float> g,
               uniform RWStructuredBuffer<float> m, uniform RWStructuredBuffer<float> vs, uniform uint off,
               uniform uint n, uniform uint vsOff, uniform uint S, uniform float lr, uniform float beta1,
               uniform float beta2, uniform float eps, uniform float wd, uniform float bc1, uniform float bc2)
{
    uint s = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (s * S >= n)
        return;
    uint end = min(s * S + S, n);
    float g2 = 0.0;
    for (uint j = s * S + lane; j < end; j += 32)
        g2 += g[off + j] * g[off + j];
    g2 = WaveActiveSum(g2) / float(end - s * S);
    float vi = beta2 * WaveReadLaneFirst(vs[vsOff + s]) + (1.0 - beta2) * g2;
    float denom = sqrt(vi / bc2) + eps;
    for (uint j = s * S + lane; j < end; j += 32)
    {
        uint i = off + j;
        float mi = beta1 * m[i] + (1.0 - beta1) * g[i];
        m[i] = mi;
        p[i] = p[i] * (1.0 - lr * wd) - lr * (mi / bc1) / denom;
    }
    if (lane == 0)
        vs[vsOff + s] = vi;
}
