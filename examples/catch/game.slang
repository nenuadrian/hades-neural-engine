// Kernels of the game loop, where an agent learns a world model of a small game while it plays and plans with it.
//
// The game is catch on a 32 x 32 screen. A ball falls under gravity and bounces off the walls and the ceiling, and the
// agent moves a paddle along the bottom two rows with the actions stay (0), left (1) and right (2). A frame is 16
// tokens, one per patch of 8 x 8 pixels in row-major order, and a token holds 160 values, the 64 pixels of the ball
// channel, the 64 pixels of the paddle channel, a one-hot of the action taken from that frame in values 128 to 130,
// and zeros up to 160, which keeps the token width a multiple of 32 for the matrix products.
//
// The game state is 8 floats, the ball position and velocity, the paddle centre, the counts of catches and misses, and
// the event of the last frame (0 none, 1 catch, 2 miss). Plans are N sequences of H actions, scored by rolling them
// through the learned model (rollout_init, gather_rollout, rollout_write and score_step) or through the true game
// (oracle_plan), and choose picks the first action of the best one on the GPU.

static const uint GW = 32;
static const uint NPATCH = 16;
static const uint PIX = 128;
static const uint TV = 160;
static const uint FT = NPATCH * TV;
static const float BALL_R = 2.0;
static const float PAD_W = 8.0;
static const float PAD_Y = 30.0;
static const float VMAX = 2.5;
static const float VX0 = 1.0;
static const float VY0 = 0.3;

uint pcg(uint v)
{
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

uint hash3(uint a, uint b, uint c)
{
    return pcg(a ^ pcg(b ^ pcg(c)));
}

// A uniform number in [0, 1) from 24 bits of the hash, exact in fp32 on all devices
float rnd(uint a, uint b, uint c)
{
    return float(hash3(a, b, c) >> 8) * (1.0 / 16777216.0);
}

float paddle_dx(uint a, float ctrl, float speed)
{
    return a == 1 ? -speed * ctrl : (a == 2 ? speed * ctrl : 0.0);
}

// One frame of the game. Returns 1 when the ball reaches the paddle rows over the paddle, 2 when it reaches them
// elsewhere, and 0 otherwise.
uint advance(inout float4 ball, inout float px, uint a, float ctrl, float speed, float gx, float gy)
{
    px = clamp(px + paddle_dx(a, ctrl, speed), 0.5 * PAD_W, float(GW) - 0.5 * PAD_W);
    float2 v = clamp(ball.zw + float2(gx, gy), -VMAX, VMAX);
    float2 p = ball.xy + v;
    float hi = float(GW) - BALL_R;
    if (p.x < BALL_R) { p.x = 2.0 * BALL_R - p.x; v.x = -v.x; }
    if (p.x > hi) { p.x = 2.0 * hi - p.x; v.x = -v.x; }
    if (p.y < BALL_R) { p.y = 2.0 * BALL_R - p.y; v.y = -v.y; }
    ball = float4(p, v);
    if (p.y + BALL_R < PAD_Y)
        return 0;
    return abs(p.x - px) <= 0.5 * PAD_W + BALL_R ? 1 : 2;
}

float4 spawn(uint seed, uint frame)
{
    float x = BALL_R + 2.0 + (float(GW) - 2.0 * BALL_R - 4.0) * rnd(seed, frame, 1u);
    return float4(x, BALL_R + 1.0, (2.0 * rnd(seed, frame, 2u) - 1.0) * VX0, VY0);
}

// ---- the game ----

// Advances the game by one frame with the action in act[0], counts catches and misses and serves a new ball after
// either. One thread does the work.
[shader("compute")]
[numthreads(32, 1, 1)]
void game_step(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> state,
               uniform RWStructuredBuffer<int> act, uniform uint seed, uniform uint frame, uniform float ctrl,
               uniform float speed, uniform float gx, uniform float gy)
{
    if (tid.x != 0)
        return;
    float4 ball = float4(state[0], state[1], state[2], state[3]);
    float px = state[4];
    uint e = advance(ball, px, uint(act[0]), ctrl, speed, gx, gy);
    if (e != 0)
    {
        state[4 + e] += 1.0;
        ball = spawn(seed, frame);
    }
    state[0] = ball.x;
    state[1] = ball.y;
    state[2] = ball.z;
    state[3] = ball.w;
    state[4] = px;
    state[7] = float(e);
}

// Writes the one-hot of act[0] into the action values of the frame at frameOff, the action taken from that frame
[shader("compute")]
[numthreads(32, 1, 1)]
void write_action(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> ring, uniform uint frameOff,
                  uniform RWStructuredBuffer<int> act)
{
    uint p = tid.x;
    if (p >= NPATCH)
        return;
    for (uint k = PIX; k < TV; k++)
        ring[frameOff + p * TV + k] = int(k - PIX) == act[0] ? 1.0 : 0.0;
}

// Draws the ball as an antialiased disc into channel 0 and the paddle as an antialiased bar into channel 1 of the
// frame at frameOff, and clears its action values
[shader("compute")]
[numthreads(256, 1, 1)]
void render(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> ring, uniform uint frameOff,
            uniform RWStructuredBuffer<float> state)
{
    uint i = tid.x;
    if (i >= FT)
        return;
    uint p = i / TV;
    uint k = i % TV;
    float v = 0.0;
    if (k < PIX)
    {
        uint q = k % 64;
        float2 c = float2(float((p % 4) * 8 + q % 8) + 0.5, float((p / 4) * 8 + q / 8) + 0.5);
        if (k < 64)
            v = clamp(BALL_R + 0.5 - length(c - float2(state[0], state[1])), 0.0, 1.0);
        else if (c.y >= PAD_Y)
            v = clamp(min(c.x - (state[4] - 0.5 * PAD_W), (state[4] + 0.5 * PAD_W) - c.x) + 0.5, 0.0, 1.0);
    }
    ring[frameOff + i] = v;
}

// ---- policies that need no model ----

// Moves the paddle towards the ball as if the controls were the normal ones, or takes a random action with
// probability eps
[shader("compute")]
[numthreads(32, 1, 1)]
void heuristic_policy(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> state,
                      uniform RWStructuredBuffer<int> act, uniform float eps, uniform uint seed, uniform uint frame)
{
    if (tid.x != 0)
        return;
    float d = state[0] - state[4];
    int a = abs(d) < 1.0 ? 0 : (d < 0.0 ? 1 : 2);
    if (rnd(seed, frame, 7u) < eps)
        a = int(hash3(seed, frame, 8u) % 3u);
    act[0] = a;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void random_policy(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<int> act, uniform uint seed,
                   uniform uint frame)
{
    if (tid.x == 0)
        act[0] = int(hash3(seed, frame, 8u) % 3u);
}

// ---- training windows ----

// inp[b] holds frames starts[b] .. starts[b] + K - 1 and target[b] the frames one later, from a ring buffer of R
// frames indexed by the absolute frame number modulo R
[shader("compute")]
[numthreads(256, 1, 1)]
void gather_frames(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> inp,
                   uniform RWStructuredBuffer<float> target, uniform RWStructuredBuffer<float> ring,
                   uniform RWStructuredBuffer<int> starts, uniform uint R, uniform uint B, uniform uint K)
{
    uint i = tid.x;
    uint per = K * FT;
    if (i >= B * per)
        return;
    uint b = i / per;
    uint j = i % per;
    uint f = uint(starts[b]) + j / FT;
    uint rest = j % FT;
    inp[i] = ring[(f % R) * FT + rest];
    target[i] = ring[((f + 1) % R) * FT + rest];
}

// losses[r] = mean over the pixel values of token r of (pred - target)^2
[shader("compute")]
[numthreads(256, 1, 1)]
void pixel_mse_forward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> losses,
                       uniform RWStructuredBuffer<float> pred, uniform RWStructuredBuffer<float> target,
                       uniform uint rows)
{
    uint r = tid.x;
    if (r >= rows)
        return;
    float s = 0.0;
    for (uint k = 0; k < PIX; k++)
    {
        float d = pred[r * TV + k] - target[r * TV + k];
        s += d * d;
    }
    losses[r] = s / float(PIX);
}

// dpred = scale * (pred - target) on the pixel values and 0 on the rest, with scale = 2 / (PIX * rows)
[shader("compute")]
[numthreads(256, 1, 1)]
void pixel_mse_backward(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> dpred,
                        uniform RWStructuredBuffer<float> pred, uniform RWStructuredBuffer<float> target,
                        uniform uint n, uniform float scale)
{
    uint i = tid.x;
    if (i < n)
        dpred[i] = i % TV < PIX ? scale * (pred[i] - target[i]) : 0.0;
}

// ---- planning ----

// N plans of H actions. Plan 0 is the best plan of the frame before, shifted by one step, plans 1 to 3 hold one
// action throughout, and the others draw an action at the first step and then keep it or draw again with
// probability 0.3 per step.
[shader("compute")]
[numthreads(64, 1, 1)]
void sample_plans(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<int> plans,
                  uniform RWStructuredBuffer<int> prev, uniform uint N, uniform uint H, uniform uint seed,
                  uniform uint frame)
{
    uint n = tid.x;
    if (n >= N)
        return;
    int a = 0;
    for (uint h = 0; h < H; h++)
    {
        if (n == 0)
            a = prev[h];
        else if (n < 4)
            a = int(n - 1);
        else if (h == 0 || rnd(seed ^ 0x9e3779b9u, frame * 64u + n, h) < 0.3)
            a = int(hash3(seed ^ 0x85ebca6bu, frame * 64u + n, h) % 3u);
        plans[n * H + h] = a;
    }
}

// Scores the plans on the true game from the current state, as a planner with a perfect model would, with the
// objective of score_step, stopping at the first catch or miss
[shader("compute")]
[numthreads(64, 1, 1)]
void oracle_plan(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> state,
                 uniform RWStructuredBuffer<int> plans, uniform RWStructuredBuffer<float> J, uniform uint N,
                 uniform uint H, uniform float ctrl, uniform float speed, uniform float gx, uniform float gy)
{
    uint n = tid.x;
    if (n >= N)
        return;
    float4 ball = float4(state[0], state[1], state[2], state[3]);
    float px = state[4];
    float j = 0.0;
    for (uint h = 0; h < H; h++)
    {
        uint e = advance(ball, px, uint(plans[n * H + h]), ctrl, speed, gx, gy);
        j -= clamp(ball.y / float(GW), 0.0, 1.0) * abs(px - ball.x);
        if (e != 0)
            break;
    }
    J[n] = j;
}

// rb[n] holds K + H frames per plan. The first K are the newest frames of the ring, with the action values of the
// newest set to the first action of plan n.
[shader("compute")]
[numthreads(256, 1, 1)]
void rollout_init(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> rb,
                  uniform RWStructuredBuffer<float> ring, uniform RWStructuredBuffer<int> plans, uniform uint newest,
                  uniform uint R, uniform uint N, uniform uint H, uniform uint K)
{
    uint i = tid.x;
    if (i >= N * K * FT)
        return;
    uint n = i / (K * FT);
    uint j = i % (K * FT);
    uint f = j / FT;
    uint rest = j % FT;
    float v = ring[((newest + 1 - K + f) % R) * FT + rest];
    if (f == K - 1 && rest % TV >= PIX)
        v = int(rest % TV - PIX) == plans[n * H] ? 1.0 : 0.0;
    rb[(n * (K + H) + f) * FT + rest] = v;
}

// inp[n] = frames h .. h + K - 1 of rb[n]
[shader("compute")]
[numthreads(256, 1, 1)]
void gather_rollout(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> inp,
                    uniform RWStructuredBuffer<float> rb, uniform uint h, uniform uint N, uniform uint H,
                    uniform uint K)
{
    uint i = tid.x;
    if (i >= N * K * FT)
        return;
    uint n = i / (K * FT);
    inp[i] = rb[(n * (K + H) + h) * FT + i % (K * FT)];
}

// Frame h + K of rb[n] = the prediction of the tokens of the newest frame of the window, clamped to [0, 1], with the
// action values set to step h + 1 of plan n
[shader("compute")]
[numthreads(256, 1, 1)]
void rollout_write(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> rb,
                   uniform RWStructuredBuffer<float> logits, uniform RWStructuredBuffer<int> plans, uniform uint h,
                   uniform uint N, uniform uint H, uniform uint K)
{
    uint i = tid.x;
    if (i >= N * FT)
        return;
    uint n = i / FT;
    uint j = i % FT;
    uint tok = j / TV;
    uint k = j % TV;
    uint T = K * NPATCH;
    float v;
    if (k < PIX)
        v = clamp(logits[(n * T + T - NPATCH + tok) * TV + k], 0.0, 1.0);
    else
        v = (h + 1 < H && int(k - PIX) == plans[n * H + h + 1]) ? 1.0 : 0.0;
    rb[(n * (K + H) + h + K) * FT + j] = v;
}

// J[n] -= (ball height / 32) * |paddle centre - ball centre| on frame `slot` of rb[n], from the centroids of the
// pixels above 0.2 in each channel, which favours plans that keep the paddle under the ball as it comes down
[shader("compute")]
[numthreads(64, 1, 1)]
void score_step(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> J,
                uniform RWStructuredBuffer<float> rb, uniform uint slot, uniform uint N, uniform uint KH)
{
    uint n = tid.x;
    if (n >= N)
        return;
    uint base = (n * KH + slot) * FT;
    float mb = 0.0, sbx = 0.0, sby = 0.0, mp = 0.0, spx = 0.0;
    for (uint p = 0; p < NPATCH; p++)
    {
        for (uint q = 0; q < 64; q++)
        {
            float x = float((p % 4) * 8 + q % 8) + 0.5;
            float y = float((p / 4) * 8 + q / 8) + 0.5;
            float b = rb[base + p * TV + q];
            float d = rb[base + p * TV + 64 + q];
            b = b > 0.2 ? b : 0.0;
            d = d > 0.2 ? d : 0.0;
            mb += b;
            sbx += b * x;
            sby += b * y;
            mp += d;
            spx += d * x;
        }
    }
    if (mb > 1.0 && mp > 1.0)
        J[n] -= clamp(sby / mb / float(GW), 0.0, 1.0) * abs(spx / mp - sbx / mb);
}

// Picks the plan with the highest score, the first of them on a tie, writes its first action to act[0] (or a random
// action with probability eps), and keeps the rest of it in prev for the next frame. One subgroup does the work.
[shader("compute")]
[numthreads(32, 1, 1)]
void choose(uint3 tid: SV_DispatchThreadID, uniform RWStructuredBuffer<float> J,
            uniform RWStructuredBuffer<int> plans, uniform RWStructuredBuffer<int> prev,
            uniform RWStructuredBuffer<int> act, uniform RWStructuredBuffer<float> best, uniform uint N,
            uniform uint H, uniform float eps, uniform uint seed, uniform uint frame)
{
    uint lane = WaveGetLaneIndex();
    float bv = -1e30;
    uint bi = 0xffffffffu;
    for (uint n = lane; n < N; n += 32)
    {
        if (J[n] > bv)
        {
            bv = J[n];
            bi = n;
        }
    }
    float m = WaveActiveMax(bv);
    uint b = WaveActiveMin(bv == m ? bi : 0xffffffffu);
    if (lane == 0)
    {
        int a = plans[b * H];
        if (rnd(seed, frame, 7u) < eps)
            a = int(hash3(seed, frame, 8u) % 3u);
        act[0] = a;
        for (uint h = 0; h + 1 < H; h++)
            prev[h] = plans[b * H + h + 1];
        prev[H - 1] = plans[b * H + H - 1];
        best[0] = m;
        best[1] = float(b);
    }
}
