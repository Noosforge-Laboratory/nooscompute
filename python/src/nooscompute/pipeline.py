"""Splits a model by layers over the ranks of a pipeline, using torch.distributed.pipelining."""

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions, get_model_state_dict, get_optimizer_state_dict, set_model_state_dict, set_optimizer_state_dict)


class _Stage(torch.nn.Sequential):
    """This rank's layers. Autocast is entered here so that it never covers the backward pass."""

    def __init__(self, layers, autocast):
        super().__init__(*layers)
        self._autocast = autocast

    def forward(self, x):
        with self._autocast():
            return super().forward(x)


class Pipelined(torch.nn.Module):
    def __init__(self, ctx, model, sequence, microbatches):
        super().__init__()
        if sequence is None:
            if not isinstance(model, torch.nn.Sequential):
                raise ValueError("A pipeline runs modules one after another. Pass prepare(model, sequence=[first, ..., last]) "
                                 "with the modules of the model in order, or use an nn.Sequential.")
            sequence = list(model)
        names = {id(m): name for name, m in model.named_modules()}
        if any(id(m) not in names for m in sequence):
            raise ValueError("Every module in the sequence must be a part of the model.")
        _check_coverage(model, sequence)
        self.ctx, self.microbatches = ctx, microbatches
        bounds = split([_trainable(m) for m in sequence], ctx.stages)
        first, last = bounds[ctx.stage], bounds[ctx.stage + 1]
        mine = sequence[first:last]
        self.stage = _Stage(mine, ctx.autocast).to(ctx.device)
        # Original parameter names, so every strategy reads the same checkpoints.
        self._prefix = {str(i): names[id(m)] for i, m in enumerate(mine)}
        self._schedule = self._shapes = self._loss_fn = None
        self.layers = (first, last)

    def forward(self, *_, **__):
        raise RuntimeError("With pipeline or hybrid this process holds only some layers. Use ctx.train_step(...).")

    def original(self, name):
        _, index, rest = name.split(".", 2)
        return f"{self._prefix[index]}.{rest}" if self._prefix[index] else rest

    def run(self, inputs, targets, loss_fn):
        """Forward and backward over all stages. Leaves scaled gradients and returns the loss on every stage."""
        ctx, group = self.ctx, self.ctx.pipe_group
        first, last = dist.get_global_rank(group, 0), dist.get_global_rank(group, ctx.stages - 1)
        # All stages use the first stage's batch. A script that seeds its data by rank would
        # otherwise silently pair one batch's inputs with another batch's targets.
        meta = [None]
        if ctx.stage == 0:
            if not (torch.is_tensor(inputs) and torch.is_tensor(targets)):
                raise TypeError("Pipeline inputs and targets must each be one tensor.")
            inputs, targets = inputs.to(ctx.device), targets.to(ctx.device).contiguous()
            meta = [(tuple(inputs.shape), tuple(targets.shape), targets.dtype)]
        dist.broadcast_object_list(meta, first, group=group, device=ctx.device)
        if self._schedule is None:
            self._shapes = meta[0]
            self._build(meta[0][0][0])
        elif self._shapes != meta[0]:
            raise ValueError(f"Every pipeline batch must have the same shape: started with {self._shapes}, got {meta[0]}. "
                             "Pad the sequences and drop the last incomplete batch.")
        if ctx.stage != 0:
            targets = torch.empty(meta[0][1], dtype=meta[0][2], device=ctx.device)
        dist.broadcast(targets, first, group=group)

        self._loss_fn, losses = loss_fn, []
        ctx.scaler.scale(torch.zeros((), device=ctx.device))  # Only the last stage has a loss, but all need the scale.
        is_last = ctx.stage == ctx.stages - 1
        self._schedule.step(*([inputs] if ctx.stage == 0 else []),
                            **({"target": targets, "losses": losses} if is_last else {}))
        loss = torch.stack([x.detach().float() for x in losses]).mean() / ctx.scaler.get_scale() if is_last \
            else torch.zeros((), device=ctx.device)
        dist.broadcast(loss, last, group=group)
        return loss

    def _build(self, batch):
        from torch.distributed.pipelining import PipelineStage, Schedule1F1B

        ctx = self.ctx
        count = self.microbatches or next((n for n in range(2 * ctx.stages, ctx.stages - 1, -1) if batch % n == 0), 0)
        if count < ctx.stages or batch % count:
            raise ValueError(f"A batch of {batch} cannot be cut into equal microbatches for {ctx.stages} stages. Use a batch size "
                             f"that is a multiple of {ctx.stages}; `microbatches` must divide it and be at least {ctx.stages}.")

        def loss(output, target):
            with ctx.autocast():
                value = self._loss_fn(output, target)
            return ctx.scaler.scale(value)

        stage = PipelineStage(self.stage, ctx.stage, ctx.stages, ctx.device, group=ctx.pipe_group)
        self._schedule = Schedule1F1B(stage, count, loss_fn=loss)

    def apply_gradients(self, optimizer, clip):
        ctx = self.ctx
        params = [p for p in self.parameters() if p.requires_grad]
        if ctx.data_world > 1:
            for p in params:
                if p.grad is None:  # Replicas must make the same calls in the same order.
                    p.grad = torch.zeros_like(p)
            for work in [dist.all_reduce(p.grad, group=ctx.data_group, async_op=True) for p in params]:
                work.wait()
            for p in params:
                p.grad /= ctx.data_world
        grads = [p.grad for p in params if p.grad is not None]
        if ctx.scaler.is_enabled():
            # An overflow in one stage must make every stage skip the step and lower its scale.
            bad = torch.stack([~g.isfinite().all() for g in grads]).any().float() if grads else torch.zeros((), device=ctx.device)
            dist.all_reduce(bad, dist.ReduceOp.MAX)
            if bad:
                for g in grads:
                    g.fill_(torch.inf)
            ctx.scaler.unscale_(optimizer)
        if clip is not None:
            total = torch.stack([g.float().norm() ** 2 for g in grads]).sum() if grads else torch.zeros((), device=ctx.device)
            dist.all_reduce(total, group=ctx.pipe_group)
            factor = (clip / (total.sqrt() + 1e-6)).clamp(max=1.0)
            for g in grads:
                g.mul_(factor)
        ctx.scaler.step(optimizer)
        ctx.scaler.update()
        optimizer.zero_grad(set_to_none=True)

    def full_state(self, optimizer=None):
        """Collects the whole model, and optimizer, in CPU memory on rank 0, one tensor at a time."""
        ctx = self.ctx
        if ctx.data_rank != 0:
            return {}, {}
        local = {("model", self.original(k)): v for k, v in get_model_state_dict(self).items()}
        groups = []
        if optimizer is not None:
            state = get_optimizer_state_dict(self, optimizer)
            for name, values in state["state"].items():
                local.update({("state", self.original(name), k): v for k, v in values.items()})
            groups = [{**g, "params": [self.original(n) for n in g["params"]]} for g in state["param_groups"]]
        tensors = {k: v for k, v in local.items() if torch.is_tensor(v)}
        described = [None] * ctx.stages
        dist.all_gather_object(described, ([(k, v.shape, v.dtype) for k, v in tensors.items()],
                                           {k: v for k, v in local.items() if k not in tensors}, groups), group=ctx.pipe_group)
        if len({len(g) for _, _, g in described}) != 1:
            raise RuntimeError("Every pipeline stage must give its optimizer the same number of parameter groups.")
        if ctx.stage != 0:
            for v in tensors.values():
                dist.send(v.detach().to(ctx.device).contiguous(), dist.get_global_rank(ctx.pipe_group, 0), group=ctx.pipe_group)
            return {}, {}
        merged = {k: v.detach().cpu() for k, v in tensors.items()}
        for i, (specs, others, _) in enumerate(described):
            merged.update(others)
            for key, shape, dtype in specs if i else []:
                buffer = torch.empty(shape, dtype=dtype, device=ctx.device)
                dist.recv(buffer, dist.get_global_rank(ctx.pipe_group, i), group=ctx.pipe_group)
                merged[key] = buffer.cpu()
        weights, states = {}, {}
        for key, v in merged.items():
            if key[0] == "model":
                weights[key[1]] = v
            else:
                states.setdefault(key[1], {})[key[2]] = v
        joined = [{**same[0], "params": [n for g in same for n in g["params"]]} for same in zip(*(g for _, _, g in described))]
        return weights, {"state": states, "param_groups": joined}

    def load_full_state(self, weights, state, optimizer):
        """Takes this stage's part of a full checkpoint."""
        local = {self.original(k): k for k in get_model_state_dict(self)}
        missing = local.keys() - weights.keys()
        if missing:
            raise RuntimeError(f"The checkpoint is for a different model; it lacks {sorted(missing)[:3]}.")
        set_model_state_dict(self, {k: weights[name] for name, k in local.items()})
        set_optimizer_state_dict(self, optimizer, {
            "state": {local[n]: v for n, v in state["state"].items() if n in local},
            "param_groups": [{**g, "params": [local[n] for n in g["params"] if n in local]} for g in state["param_groups"]],
        }, options=StateDictOptions(strict=True))


def _trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _check_coverage(model, sequence):
    seen = set()
    for m in sequence:
        for t in [*m.parameters(), *m.buffers()]:
            if id(t) in seen:
                raise ValueError("A weight is used by more than one module of the sequence (tied weights). Pipelines do not support this.")
            seen.add(id(t))
    left = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if id(t) not in seen]
    if left:
        raise ValueError(f"These parts of the model are not in the sequence, so they would not be used: {left[:5]}")


def split(sizes, stages):
    """Boundaries of contiguous groups that keep the largest group as small as possible."""
    best = {0: (0, [0])}
    for _ in range(stages):
        following = {}
        for end in range(1, len(sizes) + 1):
            # A stage without trainable weights would have no optimizer.
            options = [(max(cost, sum(sizes[start:end])), [*cuts, end])
                       for start, (cost, cuts) in best.items() if start < end and sum(sizes[start:end])]
            if options:
                following[end] = min(options, key=lambda o: o[0])
        best = following
    if len(sizes) not in best:
        raise ValueError(f"The model has too few trainable modules for {stages} pipeline stages.")
    return best[len(sizes)][1]
