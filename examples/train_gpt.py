"""A GPT-style model for every strategy. The default size does not fit one 16 GB GPU with AdamW."""
import argparse

import torch
from torch import nn
from torch.nn import functional as F

from nooscompute import train

p = argparse.ArgumentParser()
p.add_argument("--dim", type=int, default=2048)
p.add_argument("--layers", type=int, default=24)
p.add_argument("--steps", type=int, default=40)
p.add_argument("--batch-size", type=int, default=2)
p.add_argument("--length", type=int, default=256)
p.add_argument("--save-every", type=int, default=0, help="0: no checkpoints or final model")
a = p.parse_args()
VOCAB, HEADS = 8192, max(1, a.dim // 64)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(a.dim), nn.LayerNorm(a.dim)
        self.qkv, self.out = nn.Linear(a.dim, 3 * a.dim), nn.Linear(a.dim, a.dim)
        self.up, self.down = nn.Linear(a.dim, 4 * a.dim), nn.Linear(4 * a.dim, a.dim)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, -1))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class Embed(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.position = nn.Embedding(VOCAB, a.dim), nn.Embedding(a.length, a.dim)

    def forward(self, ids):
        return self.token(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = Embed()
        self.blocks = nn.ModuleList(Block() for _ in range(a.layers))
        self.head = nn.Sequential(nn.LayerNorm(a.dim), nn.Linear(a.dim, VOCAB, bias=False))

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


ctx = train.init()
torch.manual_seed(0)
model = GPT()
if ctx.is_main:
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters", flush=True)
model = ctx.prepare(model, sequence=[model.embed, *model.blocks, model.head])
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
step = ctx.load_checkpoint(model, optimizer)
torch.manual_seed(1000 * step + ctx.data_rank)
while step < a.steps:
    # Synthetic data: each sequence counts upward from a random token.
    ids = (torch.randint(VOCAB, (a.batch_size, 1)) + torch.arange(a.length + 1)).remainder(VOCAB)
    loss = ctx.train_step(model, optimizer, ids[:, :-1], ids[:, 1:],
                          lambda out, target: F.cross_entropy(out.flatten(0, 1), target.flatten()), clip=1.0)
    step += 1
    ctx.log(step, loss, lr=optimizer.param_groups[0]["lr"], samples=a.batch_size)
    if a.save_every and step % a.save_every == 0:
        ctx.save_checkpoint(model, optimizer, step)
if a.save_every:
    ctx.save_model(model)
ctx.finish()
