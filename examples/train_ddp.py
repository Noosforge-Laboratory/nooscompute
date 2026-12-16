"""A small DDP job. Replace the dataset and model with your own."""
import argparse

import torch
from torch import nn
from torch.utils.data import TensorDataset

from nooscompute import train

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--samples", type=int, default=50_000)
p.add_argument("--width", type=int, default=1024)
p.add_argument("--batch-size", type=int, default=256)
a = p.parse_args()

ctx = train.init()
torch.manual_seed(0)
x = torch.randn(a.samples, 64)
y = (x @ torch.randn(64, 10)).argmax(1)
loader = ctx.loader(TensorDataset(x, y), a.batch_size)

model = ctx.prepare(nn.Sequential(nn.Linear(64, a.width), nn.ReLU(), nn.Linear(a.width, a.width), nn.ReLU(), nn.Linear(a.width, 10)))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
step = ctx.load_checkpoint(model, optimizer)
seen = 0  # samples on this rank since the last log

for epoch in range(step // len(loader), a.epochs):
    loader.sampler.set_epoch(epoch)
    for xb, yb in loader:
        with ctx.autocast():
            loss = nn.functional.cross_entropy(model(xb.to(ctx.device)), yb.to(ctx.device))
        ctx.backward_step(loss, model, optimizer)
        step += 1
        seen += len(xb)
        if step % 10 == 0:
            ctx.log(step, loss, lr=optimizer.param_groups[0]["lr"], samples=seen, epoch=epoch)
            seen = 0
    ctx.save_checkpoint(model, optimizer, step)

ctx.save_model(model)
ctx.finish()
