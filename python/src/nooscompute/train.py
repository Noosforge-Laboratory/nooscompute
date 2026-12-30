"""Distributed training helpers for scripts started by NoosCompute.

    ctx = train.init()
    model = ctx.prepare(model)
    loader = ctx.loader(dataset, batch_size=64)
    start = ctx.load_checkpoint(model, optimizer)
    loss = ctx.train_step(model, optimizer, inputs, targets, loss_fn)

train_step works with every strategy. DDP and FSDP scripts can instead compute the loss
under ctx.autocast() and call ctx.backward_step(loss, model, optimizer).
"""

import contextlib
import hashlib
import os
import re
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .launch import emit
from .pipeline import Pipelined

KEEP_CHECKPOINTS = 2
FORMAT = 2
_NAME = re.compile(r"step-(\d{12})-([0-9a-f]{64})\.pt")


def init():
    strategy = os.environ.get("NOOS_STRATEGY", "ddp")
    stages = int(os.environ.get("NOOS_PIPELINE_PARALLEL", "1"))
    if strategy not in ("ddp", "fsdp", "pipeline", "hybrid"):
        raise RuntimeError(f"Strategy {strategy!r} is not implemented.")
    if (strategy in ("pipeline", "hybrid")) != (stages > 1) or int(os.environ["WORLD_SIZE"]) % stages:
        raise RuntimeError(f"{os.environ['WORLD_SIZE']} processes cannot run {strategy} with {stages} pipeline stages.")
    device = os.environ.get("NOOS_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl" if device == "cuda" else "gloo")
    return Context(device, strategy, os.environ.get("NOOS_MIXED_PRECISION", "no"), stages)


class Context:
    def __init__(self, device, strategy, precision, stages=1):
        if precision == "fp16" and device == "cpu":
            raise RuntimeError("fp16 training needs a GPU.")
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.device = torch.device(device, int(os.environ["LOCAL_RANK"])) if device == "cuda" else torch.device("cpu")
        self.strategy, self.precision = strategy, precision
        # Ranks of one pipeline are neighbours. Each pipeline trains on its own share of the data.
        self.stages, self.stage = stages, self.rank % stages
        self.data_rank, self.data_world = self.rank // stages, self.world // stages
        if stages > 1:
            mesh = init_device_mesh(device, (self.data_world, stages), mesh_dim_names=("data", "pipe"))
            self.data_group, self.pipe_group = mesh.get_group("data"), mesh.get_group("pipe")
        self.scaler = torch.amp.GradScaler(device, enabled=precision == "fp16")
        self._last = None
        emit("rank", rank=self.rank, world=self.world, backend=dist.get_backend(), device=str(self.device),
             stage=self.stage, data_rank=self.data_rank,
             device_name=torch.cuda.get_device_name(self.device) if device == "cuda" else "CPU")

    @property
    def is_main(self):
        return self.rank == 0

    def prepare(self, model, layers=None, sequence=None, microbatches=None):
        """Places the model on this rank's device. Create the optimizer after this call.

        FSDP splits parameters, gradients and optimizer state across ranks. It gathers one
        layer at a time while computing, so `layers` should be the repeated blocks of the
        model. By default these are the members of every nn.ModuleList.

        Pipeline and hybrid give each GPU some of the modules in `sequence`, which run one after
        another, each taking the previous one's output tensor. It is not needed for nn.Sequential.
        Each batch is cut into `microbatches` (by default up to twice the number of stages).
        """
        if self.stages > 1:
            self._same_start(model)
            total = sum(p.numel() for p in model.parameters())
            model = Pipelined(self, model, sequence, microbatches)
            emit("shard", rank=self.rank, stage=self.stage, modules=list(model.layers),
                 parameters_held=sum(p.numel() for p in model.parameters()), parameters_total=total)
            return model
        if self.strategy == "fsdp":
            return self._shard(model, layers)
        model = model.to(self.device)
        return DistributedDataParallel(model, device_ids=[self.device.index] if self.device.type == "cuda" else None)

    def _shard(self, model, layers):
        from torch.distributed.fsdp import fully_shard

        if layers is None:
            layers = [m for group in model.modules() if isinstance(group, torch.nn.ModuleList) for m in group]
        if not layers and self.is_main:
            print("FSDP: no nn.ModuleList found, so the whole model is gathered at once. "
                  "Pass prepare(model, layers=[...]) to save memory during computation.", flush=True)
        self._same_start(model)
        mesh = init_device_mesh(self.device.type, (self.world,))
        # Innermost first; each call moves just that layer to the GPU and drops the other slices.
        for layer in reversed(layers):
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        held = sum(p.to_local().numel() for p in model.parameters())
        emit("shard", rank=self.rank, parameters_held=held, parameters_total=sum(p.numel() for p in model.parameters()))
        return model

    def _same_start(self, model):
        """Each rank keeps only its own part, so all must start from rank 0's weights."""
        with torch.no_grad():
            for t in [*model.parameters(), *model.buffers()]:
                shared = t.to(self.device)
                dist.broadcast(shared, 0)
                t.copy_(shared)

    def loader(self, dataset, batch_size, shuffle=True, **kwargs):
        """batch_size is per GPU, or per pipeline. Call loader.sampler.set_epoch(epoch) every epoch."""
        sampler = DistributedSampler(dataset, num_replicas=self.data_world, rank=self.data_rank, shuffle=shuffle)
        if self.stages > 1:
            kwargs.setdefault("drop_last", True)  # Pipeline batches must all have the same shape.
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, pin_memory=self.device.type == "cuda", **kwargs)

    def autocast(self):
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(self.precision)
        return torch.autocast(self.device.type, dtype=dtype) if dtype else contextlib.nullcontext()

    def train_step(self, model, optimizer, inputs, targets, loss_fn, clip=None):
        """One forward, backward and optimizer step. Returns this batch's mean loss.

        loss_fn(output, target) must average over the batch. A pipeline applies it to each
        microbatch and averages the results.
        """
        if self.stages > 1:
            loss = model.run(inputs, targets, loss_fn)
            model.apply_gradients(optimizer, clip)
            return loss
        with self.autocast():
            loss = loss_fn(model(inputs.to(self.device)), targets.to(self.device))
        self.backward_step(loss, model, optimizer, clip)
        return loss.detach()

    def backward_step(self, loss, model, optimizer, clip=None):
        if self.stages > 1:
            raise RuntimeError("Use ctx.train_step(...) with pipeline and hybrid.")
        self.scaler.scale(loss).backward()
        if clip is not None:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        self.scaler.step(optimizer)
        self.scaler.update()
        optimizer.zero_grad(set_to_none=True)

    def log(self, step, loss, lr=None, samples=None, **extra):
        """Call on every rank. samples: how many this GPU or pipeline processed since the last log."""
        values = torch.tensor([float(loss.detach() if torch.is_tensor(loss) else loss), float(samples or 0) if self.stage == 0 else 0.0],
                              device=self.device, dtype=torch.float32)
        dist.all_reduce(values)
        now, last = time.perf_counter(), self._last  # monotonic() moves in steps of 15 ms on Windows
        self._last = (now, step)
        if not self.is_main:
            return
        elapsed = now - last[0] if last else None
        emit("metric", step=step, loss=values[0].item() / self.world, lr=lr,
             step_time_s=elapsed / (step - last[1]) if last and step > last[1] else None,
             samples_per_s=values[1].item() / elapsed if elapsed and samples else None, **extra)

    def check_replicas(self, model):
        """Fails on every rank if any rank holds different weights. FSDP and a single pipeline have no replicas."""
        if self.strategy in ("fsdp", "pipeline"):
            return
        digest = hashlib.sha256()
        for p in model.parameters():
            digest.update(p.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
        digests = [None] * self.world
        dist.all_gather_object(digests, (self.stage, digest.hexdigest()))
        if len(set(digests)) != self.stages:
            raise RuntimeError("Model weights differ between ranks; stopping instead of training on inconsistent replicas.")

    def save_checkpoint(self, model, optimizer, step):
        """Needs CPU memory on rank 0 for the full model and optimizer, and disk for three copies."""
        self.check_replicas(model)
        # All strategies save the same unsharded format, so a job can resume under any of them.
        weights, state = model.full_state(optimizer) if self.stages > 1 else get_state_dict(model, optimizer, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        error = None
        if self.is_main:
            try:
                self._write(weights, state, step)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
        # Every rank learns of a failed write, so none waits forever or continues unsaved.
        status = [error]
        dist.broadcast_object_list(status)
        if status[0]:
            raise RuntimeError(f"Checkpoint not saved: {status[0]}")

    def _write(self, weights, state, step):
        folder = Path("checkpoints")
        folder.mkdir(exist_ok=True)
        part = folder / "writing.part"
        with part.open("wb") as f:
            torch.save({"format": FORMAT, "model": weights, "optimizer": state, "scaler": self.scaler.state_dict(), "step": step}, f)
            f.flush()
            os.fsync(f.fileno())
        final = folder / f"step-{step:012d}-{_digest(part)}.pt"
        part.replace(final)
        link = Path("checkpoint.pt.new")
        link.unlink(missing_ok=True)
        os.link(final, link)
        link.replace("checkpoint.pt")
        for old in _candidates(folder)[KEEP_CHECKPOINTS:]:
            old.unlink()
        emit("checkpoint", step=step, file=final.as_posix())

    def load_checkpoint(self, model, optimizer):
        """Loads the newest intact checkpoint on every rank and returns its step, or 0 if none."""
        choice = [None]
        if self.is_main:
            roots = [Path("checkpoints")]
            if os.environ.get("NOOS_RESUME_DIR"):
                roots.append(Path(os.environ["NOOS_RESUME_DIR"]))
            found = sorted((c for r in roots for c in _candidates(r)), key=lambda c: c.name, reverse=True)
            choice[0] = next((str(c) for c in found if _NAME.fullmatch(c.name)[2] == _digest(c)), None)
            if choice[0] is None and (found or os.environ.get("NOOS_RESUME_DIR")):
                choice[0] = "missing"
        dist.broadcast_object_list(choice)
        if choice[0] is None:
            return 0
        if choice[0] == "missing":
            raise RuntimeError("A resume was requested but no intact checkpoint was found.")
        # Memory-mapped: ranks share one copy instead of each reading the full state.
        data = torch.load(choice[0], map_location="cpu", weights_only=True, mmap=True)
        if data.get("format") != FORMAT:
            raise RuntimeError("This checkpoint was made by an older NoosCompute version and cannot be resumed.")
        if self.stages > 1:
            model.load_full_state(data["model"], data["optimizer"], optimizer)
        else:
            set_state_dict(model, optimizer, model_state_dict=data["model"], optim_state_dict=data["optimizer"],
                           options=StateDictOptions(full_state_dict=True))
        self.scaler.load_state_dict(data["scaler"])
        self.check_replicas(model)
        if self.is_main:
            emit("resume", step=data["step"])
        return data["step"]

    def save_model(self, model, name="model.pt"):
        self.check_replicas(model)
        weights = model.full_state()[0] if self.stages > 1 else get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if self.is_main:
            torch.save(weights, name)
        dist.barrier()

    def finish(self):
        if self.device.type == "cuda":
            emit("memory", rank=self.rank, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                 total_mib=torch.cuda.get_device_properties(self.device).total_memory / 2**20)
        dist.barrier()
        dist.destroy_process_group()


def _digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest_310(f)


def _digest_310(f):
    h = hashlib.sha256()
    while chunk := f.read(1 << 20):
        h.update(chunk)
    return h.hexdigest()


def _candidates(root):
    return sorted((p for p in root.rglob("step-*.pt") if _NAME.fullmatch(p.name)), key=lambda p: p.name, reverse=True)
