"""Train or evaluate BoximeLM on space-separated Chinese words."""
import argparse
from collections import Counter
from dataclasses import asdict
import itertools
import json
import math
import os
from pathlib import Path
import random
import time

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    raise SystemExit("Missing PyTorch; install dependencies with: python3 -m pip install -r requirements.txt") from exc

if __package__:
    from .model import BoximeLM, Config, P_MAX, inputs
else:
    from model import BoximeLM, Config, P_MAX, inputs


PAD, UNK = 0, 1


def vocabulary(path, size=32768):
    with path.open(encoding="utf-8") as stream:
        counts = Counter(word for line in stream for word in line.split())
    reserved = ["<pad>", "<unk>"]
    for word in reserved:
        counts.pop(word, None)
    if not counts:
        raise ValueError(f"No training words in {path}")
    return reserved + [word for word, _ in counts.most_common(size - len(reserved))]


def sequences(path, lookup):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            ids = [lookup.get(w, UNK) for w in line.split()]
            # One-word overlap retains the target at every window boundary.
            for start in range(0, len(ids) - 1, P_MAX):
                yield ids[start:start + P_MAX + 1]


def batches(path, lookup, batch_size, shuffle_seed=None):
    rng = random.Random(shuffle_seed)
    stream = sequences(path, lookup)
    buckets = {n: [] for n in (8, 16, 32, 64, P_MAX)}
    while chunk := list(itertools.islice(stream, 8192)):
        if shuffle_seed is not None:
            rng.shuffle(chunk)
        for row in chunk:
            width = next(n for n in buckets if n >= len(row) - 1)
            group = buckets[width]
            group.append(row + [PAD] * (width + 1 - len(row)))
            if len(group) == batch_size:
                yield torch.tensor(group)
                group.clear()
    for group in buckets.values():
        if group:
            yield torch.tensor(group)


def resolve_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if device.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise ValueError("MPS was requested but is not available")
    if device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise ValueError("XPU was requested but is not available")
    if device.type not in ("cpu", "cuda", "mps", "xpu"):
        raise ValueError(f"Unsupported device type: {device.type}")
    return device


def amp_dtype(device, requested="auto"):
    if requested == "off":
        return None
    if device.type == "cpu":
        if requested == "auto":
            return None
        raise ValueError("CPU training does not support --amp; use --amp off")
    if requested == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "xpu":
            supported = getattr(torch.xpu, "is_bf16_supported", None)
            return torch.bfloat16 if supported is not None and supported() else None
        return None
    dtype = torch.bfloat16 if requested == "bf16" else torch.float16
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 is not supported on this CUDA device")
    return dtype


def forward_batch(model, batch, device, dtype=None):
    batch = batch.to(device)
    x, target = batch[:, :-1], batch[:, 1:].flatten()

    def step():
        # Right padding cannot affect earlier queries under a causal mask.
        logits = model(*inputs(x, cached=False))[0].flatten(0, 1)
        return logits, F.cross_entropy(logits, target, ignore_index=PAD)

    if dtype is None:
        logits, loss = step()
    else:
        with torch.autocast(device_type=device.type, dtype=dtype):
            logits, loss = step()
    return logits, target, loss


@torch.no_grad()
def evaluate(model, path, lookup, batch_size, device, amp="auto"):
    model.eval()
    dtype = amp_dtype(device, amp)
    total = hits1 = hits5 = unknown = 0
    nll = 0.0
    for batch in batches(path, lookup, batch_size):
        logits, y, loss = forward_batch(model, batch, device, dtype)
        valid = y != PAD
        count = valid.sum().item()
        nll += count * loss.item()
        total += count
        unknown += (y == UNK).sum().item()
        best = logits.topk(min(5, logits.shape[-1]), dim=-1).indices
        hit = (best == y[:, None]) & (y[:, None] > UNK)
        hits1 += hit[:, 0].sum().item()
        hits5 += hit.any(dim=-1).sum().item()
    if not total:
        raise ValueError(f"No word boundaries in {path}")
    return {"words": total, "top1": hits1 / total, "top5": hits5 / total,
            "perplexity": math.exp(nll / total), "oov": unknown / total}


def save(path, model, vocab, optimizer, schedule, step, epoch, offset):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(config=asdict(model.cfg), model=model.state_dict(), vocab=vocab,
                    optimizer=optimizer.state_dict(), schedule=schedule,
                    step=step, epoch=epoch, offset=offset, qat_bits=model.qat_bits), tmp)
    os.replace(tmp, path)


def train(args):
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    train_path = args.data / "train.txt"
    schedule = {k: getattr(args, k) for k in ("steps", "batch_size", "lr", "seed", "qat", "qat_steps")}
    step = epoch = offset = 0
    if args.resume or args.evaluate:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        vocab = state["vocab"]
        model = BoximeLM(Config(**state["config"]))
        model.load_state_dict(state["model"])
        model.qat_bits = state["qat_bits"]
    else:
        vocab = vocabulary(train_path)
        model = BoximeLM(Config(vocab_size=len(vocab)))
    model.to(device)
    lookup = {word: i for i, word in enumerate(vocab)}
    if args.evaluate:
        metrics = evaluate(model, args.data / (args.evaluate + ".txt"), lookup, args.batch_size, device, args.amp)
        print(json.dumps({args.evaluate: metrics}))
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    if args.resume:
        if schedule != state["schedule"]:
            raise ValueError("Resume with the checkpoint's training options")
        optimizer.load_state_dict(state["optimizer"])
        step, epoch, offset = state["step"], state["epoch"], state["offset"]
        del state
    dtype = amp_dtype(device, args.amp)
    use_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    print(f"{device} parameters={sum(p.numel() for p in model.parameters())} step={step} amp={dtype}",
          flush=True)
    warmup = min(500, max(1, args.steps // 20))
    start_time = time.monotonic()
    while step < args.steps:
        stream = batches(train_path, lookup, args.batch_size, args.seed + epoch)
        for batch in itertools.islice(stream, offset, None):
            step += 1
            offset += 1
            progress = max(0, step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * min(1, step / warmup) * (0.55 + 0.45 * math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = lr
            if step > args.steps - args.qat_steps:
                model.qat_bits = {"W8A16": 16, "W8A8": 8}[args.qat]
            optimizer.zero_grad(set_to_none=True)
            _, _, loss = forward_batch(model, batch, device, dtype)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            if step == 1 or step % 100 == 0 or step == args.steps:
                print(f"step={step} loss={loss.item():.4f} lr={lr:.2g} A={model.qat_bits} "
                      f"elapsed={time.monotonic()-start_time:.1f}s", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save(args.checkpoint, model, vocab, optimizer, schedule, step, epoch, offset)
            if step == args.steps:
                return
        if not offset:
            raise ValueError(f"No word boundaries in {train_path}")
        epoch, offset = epoch + 1, 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, mps, or xpu")
    p.add_argument("--amp", choices=("auto", "off", "bf16", "fp16"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qat", choices=("W8A16", "W8A8"), default="W8A16")
    p.add_argument("--qat-steps", type=int, default=0)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--evaluate", choices=("val", "test"))
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.save_every, args.lr) <= 0 or not 0 <= args.qat_steps <= args.steps:
        p.error("Check positive hyperparameters and 0 <= qat-steps <= steps")
    train(args)


if __name__ == "__main__":
    main()
