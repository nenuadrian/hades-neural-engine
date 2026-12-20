"""Times a training step of the GPT-2 that hne_shaders trains, written in PyTorch, for a comparison with shaders_bench.

The model has the shape and the parts of the GPT-2 in gpt2.slang (LayerNorm, tanh GELU, learned positions and a token
embedding tied to the head) at the d6 shape of llm.c by default, and AdamW updates it. As in shaders_bench, the steps
train on one batch of random tokens, and the time of a step runs from the forward pass to the loss read back.

    pip install torch
    python examples/bench/pytorch_step.py --device mps
"""

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, C, NH):
        super().__init__()
        self.NH = NH
        self.ln1 = nn.LayerNorm(C)
        self.qkv = nn.Linear(C, 3 * C)
        self.proj = nn.Linear(C, C)
        self.ln2 = nn.LayerNorm(C)
        self.fc = nn.Linear(C, 4 * C)
        self.fc_proj = nn.Linear(4 * C, C)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.NH, C // self.NH).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.fc_proj(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))


class GPT2(nn.Module):
    def __init__(self, V, T, L, NH, C):
        super().__init__()
        self.wte = nn.Embedding(V, C)
        self.wpe = nn.Embedding(T, C)
        self.blocks = nn.ModuleList(Block(C, NH) for _ in range(L))
        self.ln_f = nn.LayerNorm(C)
        # The init of gpt2_init, N(0, 0.02) for the weights with the projections into the residual stream scaled by
        # 1 / sqrt(2 L), and zeros for the biases.
        for name, p in self.named_parameters():
            if p.dim() == 1:
                continue  # LayerNorm keeps its ones and zeros, and the Linear biases start at zero below
            std = 0.02 / (2 * L) ** 0.5 if name.endswith("proj.weight") else 0.02
            nn.init.normal_(p, std=std)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.ln_f(x) @ self.wte.weight.T  # the head shares the token embedding
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    parser.add_argument("--V", type=int, default=50304)
    parser.add_argument("--L", type=int, default=6)
    parser.add_argument("--NH", type=int, default=6)
    parser.add_argument("--C", type=int, default=384)
    parser.add_argument("--B", type=int, default=16)
    parser.add_argument("--T", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = GPT2(args.V, args.T, args.L, args.NH, args.C).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    x = torch.randint(0, 50257, (args.B, args.T), device=args.device)
    y = torch.randint(0, 50257, (args.B, args.T), device=args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"gpt2 in PyTorch {torch.__version__} on {args.device}, {n_params / 1e6:.1f}M parameters, "
          f"B {args.B} T {args.T}")

    def step():
        loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return loss.item()  # waits for the GPU

    for _ in range(3):  # warm-up
        step()
    times = []
    for _ in range(args.steps):
        t0 = time.perf_counter()
        loss = step()
        times.append(time.perf_counter() - t0)
    ms = sorted(times)[len(times) // 2] * 1e3
    print(f"  step      {ms:8.2f} ms  {args.B * args.T / ms * 1e3:8.0f} tok/s  (median of {args.steps})")
    print(f"  loss after {3 + args.steps} steps on one batch {loss:.4f}")


if __name__ == "__main__":
    main()
