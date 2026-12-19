// Kernels for the transformer block of nanochat (karpathy/nanochat, nanochat/gpt.py at commit 92d63d4), in fp32.
// They cover what differs from GPT-2, namely RMSNorm without parameters, rotary position embeddings, QK norm, the
// ReLU^2 MLP and the softcapped output, while gpt2.slang supplies fill, residual addition, the attention softmax
// and AdamW. Row kernels give each row to one 32-lane subgroup, as in gpt2.slang.

// tanh with its argument clamped to [-9, 9], beyond which tanh rounds to +-1 in fp32 anyway, since fast-math tanh on
// Metal returns NaN for large arguments
float tanh_clamped(float a)
{
    return tanh(clamp(a, -9.0, 9.0));
}

// ---- token embedding ----

// out[b,t] = wte[token[b,t]]
[shader("compute")]
[numthreads(256, 1, 1)]
void embed_forward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> out,
                   uniform RWStructuredBuffer<float> p, uniform RWStructuredBuffer<int> tokens,
                   uniform uint wteOff, uniform uint BT, uniform uint C)
{
    uint i = tid.x;
    if (i >= BT * C)
        return;
    out[i] = p[wteOff + uint(tokens[i / C]) * C + i % C];
}

// dwte[token[b,t]] += dout[b,t], with atomics because tokens repeat within a batch
[shader("compute")]
[numthreads(256, 1, 1)]
void embed_backward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> g,
                    uniform RWStructuredBuffer<float> dout, uniform RWStructuredBuffer<int> tokens,
                    uniform uint wteOff, uniform uint BT, uniform uint C)
{
    uint i = tid.x;
    if (i >= BT * C)
        return;
    InterlockedAdd(g[wteOff + uint(tokens[i / C]) * C + i % C], dout[i]);
}

// ---- RMSNorm without parameters, out = gain * x / sqrt(mean(x^2) + eps), one subgroup per row ----

// Saves the reciprocal root mean square of each row for the backward pass. QK norm uses it with rows of one head
// and gain 1.2.
[shader("compute")]
[numthreads(256, 1, 1)]
void rmsnorm_forward(uint3 tid: SV_DispatchThreadID,
                     uniform RWStructuredBuffer<float> out, uniform uint outOff,
                     uniform RWStructuredBuffer<float> rstd, uniform uint rstdOff,
                     uniform RWStructuredBuffer<float> inp, uniform uint inpOff,
                     uniform uint N, uniform uint C, uniform float gain, uniform float eps)
{
    uint row = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (row >= N)
        return;
    uint base = inpOff + row * C;
    float s = 0.0;
    for (uint i = lane; i < C; i += 32)
    {
        float x = inp[base + i];
        s += x * x;
    }
    float r = 1.0 / sqrt(WaveActiveSum(s) / float(C) + eps);
    for (uint i = lane; i < C; i += 32)
        out[outOff + row * C + i] = gain * inp[base + i] * r;
    if (lane == 0)
        rstd[rstdOff + row] = r;
}

// dinp = beta * dinp + gain * rstd * (dout - xhat * mean(dout * xhat)) with xhat = x * rstd. dinp may be the same
// storage as dout, since each lane reads an element before writing it.
[shader("compute")]
[numthreads(256, 1, 1)]
void rmsnorm_backward(uint3 tid: SV_DispatchThreadID,
                      uniform RWStructuredBuffer<float> dinp, uniform uint dinpOff, uniform float beta,
                      uniform RWStructuredBuffer<float> dout, uniform uint doutOff,
                      uniform RWStructuredBuffer<float> inp, uniform uint inpOff,
                      uniform RWStructuredBuffer<float> rstd, uniform uint rstdOff,
                      uniform uint N, uniform uint C, uniform float gain)
{
    uint row = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (row >= N)
        return;
    float r = rstd[rstdOff + row];
    float dot = 0.0;
    for (uint i = lane; i < C; i += 32)
        dot += dout[doutOff + row * C + i] * inp[inpOff + row * C + i] * r;
    dot = WaveActiveSum(dot) / float(C);
    for (uint i = lane; i < C; i += 32)
    {
        float xhat = inp[inpOff + row * C + i] * r;
        float d = gain * r * (dout[doutOff + row * C + i] - xhat * dot);
        uint j = dinpOff + row * C + i;
        dinp[j] = (beta != 0.0 ? beta * dinp[j] : 0.0) + d;
    }
}

// ---- rotary position embeddings ----

// The half head size is called hh, since MoltenVK translates SPIR-V to MSL with names kept and half is a type in MSL.
// In place on a (B*T, C) buffer of NH heads of size hd. For the pair (x1, x2) = (x[d], x[d + hd/2]) of a head at
// position t, y1 = x1 cos + x2 sin and y2 = -x1 sin + x2 cos, the convention of nanochat. cs holds cos and then sin,
// each (maxT, hd/2).
[shader("compute")]
[numthreads(256, 1, 1)]
void rotary_forward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> x, uniform uint xOff,
                    uniform RWStructuredBuffer<float> cs, uniform uint maxT,
                    uniform uint BT, uniform uint T, uniform uint C, uniform uint hd)
{
    uint i = tid.x;
    uint hh = hd / 2;
    if (i >= BT * (C / 2))
        return;
    uint bt = i / (C / 2);
    uint j = i % (C / 2);
    uint d = j % hh;
    uint at = xOff + bt * C + (j / hh) * hd + d;
    uint t = bt % T;
    float c = cs[t * hh + d];
    float s = cs[maxT * hh + t * hh + d];
    float x1 = x[at];
    float x2 = x[at + hh];
    x[at] = x1 * c + x2 * s;
    x[at + hh] = x2 * c - x1 * s;
}

// The transposed rotation, in place on the gradient, dx1 = dy1 cos - dy2 sin and dx2 = dy1 sin + dy2 cos
[shader("compute")]
[numthreads(256, 1, 1)]
void rotary_backward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> dx, uniform uint dxOff,
                     uniform RWStructuredBuffer<float> cs, uniform uint maxT,
                     uniform uint BT, uniform uint T, uniform uint C, uniform uint hd)
{
    uint i = tid.x;
    uint hh = hd / 2;
    if (i >= BT * (C / 2))
        return;
    uint bt = i / (C / 2);
    uint j = i % (C / 2);
    uint d = j % hh;
    uint at = dxOff + bt * C + (j / hh) * hd + d;
    uint t = bt % T;
    float c = cs[t * hh + d];
    float s = cs[maxT * hh + t * hh + d];
    float d1 = dx[at];
    float d2 = dx[at + hh];
    dx[at] = d1 * c - d2 * s;
    dx[at + hh] = d1 * s + d2 * c;
}

// ---- ReLU^2 ----

[shader("compute")]
[numthreads(256, 1, 1)]
void relu2_forward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> out, uniform uint outOff,
                   uniform RWStructuredBuffer<float> inp, uniform uint inpOff, uniform uint n)
{
    uint i = tid.x;
    if (i >= n)
        return;
    float r = max(inp[inpOff + i], 0.0);
    out[outOff + i] = r * r;
}

// dinp = 2 relu(inp) * dout, where dinp may be the same storage as dout
[shader("compute")]
[numthreads(256, 1, 1)]
void relu2_backward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> dinp, uniform uint dinpOff,
                    uniform RWStructuredBuffer<float> inp, uniform uint inpOff,
                    uniform RWStructuredBuffer<float> dout, uniform uint doutOff, uniform uint n)
{
    uint i = tid.x;
    if (i >= n)
        return;
    dinp[dinpOff + i] = 2.0 * max(inp[inpOff + i], 0.0) * dout[doutOff + i];
}

// ---- softcapped output and cross-entropy ----

// logits become cap * tanh(logits / cap) in place over the first Vr entries of each row, with zeros in the padding up
// to V, then probs = softmax over the first Vr entries and losses[row] = -log probs[target], one subgroup per row
[shader("compute")]
[numthreads(256, 1, 1)]
void softcap_crossentropy_forward(uint3 tid: SV_DispatchThreadID,
                                  uniform RWStructuredBuffer<float> probs, uniform RWStructuredBuffer<float> logits,
                                  uniform RWStructuredBuffer<float> losses, uniform RWStructuredBuffer<int> targets,
                                  uniform uint BT, uniform uint V, uniform uint Vr, uniform float cap)
{
    uint r = tid.x / 32;
    uint lane = WaveGetLaneIndex();
    if (r >= BT)
        return;
    uint base = r * V;
    float mx = -1e30;
    for (uint v = lane; v < V; v += 32)
    {
        float c = v < Vr ? cap * tanh_clamped(logits[base + v] / cap) : 0.0;
        logits[base + v] = c;
        if (v < Vr)
            mx = max(mx, c);
    }
    mx = WaveActiveMax(mx);
    float sum = 0.0;
    for (uint v = lane; v < Vr; v += 32)
        sum += exp(logits[base + v] - mx);
    sum = WaveActiveSum(sum);
    float inv = 1.0 / sum;
    for (uint v = lane; v < V; v += 32)
        probs[base + v] = v < Vr ? exp(logits[base + v] - mx) * inv : 0.0;
    if (lane == 0)
        losses[r] = log(sum) + mx - logits[base + uint(targets[r])];
}

// dlogits = (probs - onehot(target)) * dloss * (1 - (capped / cap)^2), the softcap derivative written through the
// capped logits, and zero in the padding
[shader("compute")]
[numthreads(256, 1, 1)]
void softcap_crossentropy_backward(uint3 tid: SV_DispatchThreadID,
                                   uniform RWStructuredBuffer<float> dlogits, uniform RWStructuredBuffer<float> probs,
                                   uniform RWStructuredBuffer<float> logits, uniform RWStructuredBuffer<int> targets,
                                   uniform uint BT, uniform uint V, uniform uint Vr, uniform float dloss,
                                   uniform float cap)
{
    uint i = tid.x;
    if (i >= BT * V)
        return;
    uint v = i % V;
    if (v >= Vr)
    {
        dlogits[i] = 0.0;
        return;
    }
    float ind = (int(v) == targets[i / V]) ? 1.0 : 0.0;
    float t = logits[i] / cap;
    dlogits[i] = (probs[i] - ind) * dloss * (1.0 - t * t);
}
