"""Write a reference state for the nanochat model of hne_shaders, from PyTorch in float64 on the CPU.

The model follows nanochat/gpt.py (karpathy/nanochat at commit 92d63d4) as far as hne_shaders implements it, with
RMSNorm without parameters after the token embedding, before each block and before the head, rotary embeddings with
base 100000 rotating by -theta, QK norm with gain 1.2, a ReLU^2 MLP, an untied lm_head and logits softcapped at 15.
The value embeddings, the smear gate, the residual and x0 lambdas, the backout term and the sliding windows of that
commit are left out, as in the C++ model. The optimizer steps copy adamw_step_fused and muon_step_fused of
nanochat/optim.py line for line, without torch.compile, with the AdamW groups and learning rates of setup_optimizer.

The weights start from the init_weights of nanochat, with small random values in the two projections that nanochat
starts at zero, which gives nonzero gradients to all block matrices. Run

    python reference.py --out nanochat_state.bin
    ./nanochat_check nanochat_state.bin --device metal
"""

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

MAGIC, VERSION = 20261219, 1
EPS = float(torch.finfo(torch.float32).eps)  # F.rms_norm on fp32 tensors
POLAR_EXPRESS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]
NAMES = ["wte", "qkvw", "attprojw", "fcw", "fcprojw", "lm_head"]


def shapes(V, L, C):
    return {"wte": (V, C), "qkvw": (L, 3 * C, C), "attprojw": (L, C, C), "fcw": (L, 4 * C, C),
            "fcprojw": (L, C, 4 * C), "lm_head": (V, C)}


def init(V, L, C, gen):
    """init_weights of nanochat, then uniform noise of a tenth of the block scale in the zero projections."""
    s = 3 ** 0.5 * C ** -0.5
    P = {"wte": torch.randn(V, C, generator=gen) * 0.8, "lm_head": torch.randn(V, C, generator=gen) * 0.001,
         "qkvw": (torch.rand(L, 3 * C, C, generator=gen) * 2 - 1) * s,
         "fcw": (torch.rand(L, 4 * C, C, generator=gen) * 2 - 1) * s * 0.4,
         "attprojw": (torch.rand(L, C, C, generator=gen) * 2 - 1) * s * 0.1,
         "fcprojw": (torch.rand(L, C, 4 * C, generator=gen) * 2 - 1) * s * 0.1}
    return {k: P[k].float() for k in NAMES}


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=EPS)


def rotary(maxT, hd, base=100000):
    """_precompute_rotary_embeddings of nanochat, in fp32."""
    channel_range = torch.arange(0, hd, 2, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (channel_range / hd))
    freqs = torch.outer(torch.arange(maxT, dtype=torch.float32), inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


def forward(P, x, y, a):
    B, T = x.shape
    L, C, NH, Vr = a.L, a.C, a.NH, a.Vreal
    hd = C // NH
    cos, sin = rotary(a.maxT, hd)
    cos, sin = cos[None, :T, None, :].double(), sin[None, :T, None, :].double()
    h = norm(F.embedding(x, P["wte"]))
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    for l in range(L):
        u = norm(h)
        q, k, v = (u @ P["qkvw"][l, i * C:(i + 1) * C].T for i in range(3))
        q, k, v = (t.view(B, T, NH, hd) for t in (q, k, v))
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q) * 1.2, norm(k) * 1.2
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att.masked_fill(~causal, float("-inf")).softmax(-1)
        yv = (att @ v).transpose(1, 2).reshape(B, T, C)
        h = h + yv @ P["attprojw"][l].T
        h = h + F.relu(norm(h) @ P["fcw"][l].T).square() @ P["fcprojw"][l].T
    logits = (norm(h) @ P["lm_head"].T)[..., :Vr]
    logits = 15 * torch.tanh(logits / 15)
    return F.cross_entropy(logits.reshape(-1, Vr), y.reshape(-1)), logits


def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, wd):
    p.mul_(1 - lr * wd)
    exp_avg.lerp_(grad, 1 - beta1)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2)
    bias1 = 1 - beta1 ** step
    bias2 = 1 - beta2 ** step
    denom = (exp_avg_sq / bias2).sqrt() + eps
    p.add_(exp_avg / denom, alpha=-lr / bias1)


def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer, momentum, lr, wd, beta2,
                    ns_steps, red_dim):
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    X = g
    target = X.norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in POLAR_EXPRESS[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in POLAR_EXPRESS[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm)
    v_mean = g.square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second_momentum_buffer.lerp_(v_mean, 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * (step_size * (v_norm / v_norm_new.clamp_min(1e-10)))
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="nanochat_state.bin")
    ap.add_argument("--V", type=int, default=512, help="padded vocabulary")
    ap.add_argument("--Vreal", type=int, default=500)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--NH", type=int, default=2)
    ap.add_argument("--C", type=int, default=128)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.maxT = a.T
    gen = torch.Generator().manual_seed(a.seed)
    P32 = init(a.V, a.L, a.C, gen)
    x = torch.randint(0, a.Vreal, (a.B, a.T), generator=gen)
    y = torch.randint(0, a.Vreal, (a.B, a.T), generator=gen)

    P = {k: t.double().requires_grad_() for k, t in P32.items()}
    loss, logits = forward(P, x, y, a)
    loss.backward()
    grads = {k: P[k].grad.clone() for k in NAMES}

    # nanochat's optimizer, from the same start
    dm = (a.C / 768) ** -0.5
    adam = {"lm_head": (0.004 * dm, 0.8, 0.96, 0.01), "wte": (0.2 * dm, 0.8, 0.995, 0.001)}
    stacks = {"qkvw": (3 * a.L, a.C, a.C), "attprojw": (a.L, a.C, a.C), "fcw": (a.L, 4 * a.C, a.C),
              "fcprojw": (a.L, a.C, 4 * a.C)}
    momentum, beta2, wd = 0.95, 0.9, 0.0
    S = {k: t.double().clone() for k, t in P32.items()}
    state = {k: [torch.zeros_like(S[k]), torch.zeros_like(S[k])] for k in adam}
    for k, (n, r, c) in stacks.items():
        state[k] = [torch.zeros(n, r, c, dtype=torch.float64),
                    torch.zeros((n, r, 1) if r >= c else (n, 1, c), dtype=torch.float64)]
    step_losses = []
    for step in range(1, a.steps + 1):
        Q = {k: t.clone().requires_grad_() for k, t in S.items()}
        l, _ = forward(Q, x, y, a)
        l.backward()
        step_losses.append(l.item())
        with torch.no_grad():
            for k, (lr, b1, b2, wdk) in adam.items():
                adamw_step_fused(S[k], Q[k].grad, *state[k], step, lr, b1, b2, 1e-10, wdk)
            for k, (n, r, c) in stacks.items():
                p = S[k].view(n, r, c)
                muon_step_fused(Q[k].grad.view(n, r, c).clone(), p, *state[k], momentum,
                                a.muon_lr * max(1.0, r / c) ** 0.5, wd, beta2, 5, -1 if r >= c else -2)

    n = sum(t.numel() for t in P32.values())
    hi = np.zeros(256, dtype=np.int32)
    hi[:12] = [MAGIC, VERSION, a.V, a.Vreal, a.maxT, a.L, a.NH, a.C, a.B, a.T, n, a.steps]
    hf = np.zeros(256, dtype=np.float32)
    hf[:8] = [15.0, 1.2, EPS, 100000.0, a.muon_lr, momentum, beta2, wd]
    flat = lambda d: np.concatenate([d[k].detach().numpy().astype(np.float32).ravel() for k in NAMES])
    with open(a.out, "wb") as f:
        for arr in (hi, hf, flat(P32), x.numpy().astype(np.int32), y.numpy().astype(np.int32),
                    logits.detach().numpy().astype(np.float32), np.float32([loss.item()]), flat(grads),
                    np.float32(step_losses)):
            f.write(np.ascontiguousarray(arr).tobytes())
    print(f"{a.out}: {n} parameters, loss {loss.item():.6f}, losses over {a.steps} steps "
          + " ".join(f"{v:.6f}" for v in step_losses))


if __name__ == "__main__":
    main()
