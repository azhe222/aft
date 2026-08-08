"""Train AFT-conv on ImageNet-1K with the DeiT recipe used by the paper."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from timm.data import Mixup, create_transform
from timm.loss import SoftTargetCrossEntropy

from .vision import AFTConvImageClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AFT-conv ImageNet-1K reproduction")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/imagenet_aft_conv"))
    parser.add_argument("--variant", choices=("tiny", "small"), default="small")
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--kernel-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--effective-batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "none":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def lr_at_step(
    step: int,
    *,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp: str):
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast_context(device, amp):
            logits = model(images)
            loss_sum += float(nn.functional.cross_entropy(logits, targets, reduction="sum"))
        correct += int((logits.argmax(dim=1) == targets).sum())
        count += targets.numel()
    return {"loss": loss_sum / count, "top1": 100.0 * correct / count}


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        args.amp = "none"

    if args.effective_batch_size % args.micro_batch_size:
        raise ValueError("effective batch size must be divisible by micro batch size")
    accumulation_steps = args.effective_batch_size // args.micro_batch_size

    train_path, validation_path = args.data_dir / "train", args.data_dir / "val"
    if not train_path.is_dir() or not validation_path.is_dir():
        raise FileNotFoundError(
            "ImageNet must use ImageFolder layout: <data-dir>/train and <data-dir>/val"
        )
    train_transform = create_transform(
        input_size=224,
        is_training=True,
        color_jitter=0.4,
        auto_augment="rand-m9-mstd0.5-inc1",
        interpolation="bicubic",
        re_prob=0.25,
        re_mode="pixel",
        re_count=1,
    )
    validation_transform = create_transform(
        input_size=224,
        is_training=False,
        interpolation="bicubic",
        crop_pct=0.875,
    )
    train_set = ImageFolder(train_path, transform=train_transform)
    validation_set = ImageFolder(validation_path, transform=validation_transform)
    loader_options = {
        "batch_size": args.micro_batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_options)
    validation_loader = DataLoader(
        validation_set, shuffle=False, drop_last=False, **loader_options
    )

    if args.variant == "tiny":
        dim, default_heads, default_kernel = 192, 192, 11
    else:
        dim, default_heads, default_kernel = 384, 384, 15
    heads = args.heads or default_heads
    kernel_size = args.kernel_size or default_kernel
    model = AFTConvImageClassifier(
        dim=dim,
        depth=12,
        heads=heads,
        kernel_size=kernel_size,
        drop_path_rate=0.1,
    ).to(device)

    # DeiT scales its 5e-4 reference LR linearly from batch size 512.
    base_lr = args.learning_rate * args.effective_batch_size / 512
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and args.amp == "fp16")
    )
    mixup = Mixup(
        mixup_alpha=0.8,
        cutmix_alpha=1.0,
        prob=1.0,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=0.1,
        num_classes=1000,
    )
    soft_target_loss = SoftTargetCrossEntropy()
    steps_per_epoch = math.ceil(len(train_loader) / accumulation_steps)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    optimizer_step = 0
    start_epoch = 0
    best_top1 = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        optimizer_step = checkpoint["optimizer_step"]
        start_epoch = checkpoint["epoch"] + 1
        best_top1 = checkpoint["best_top1"]

    args.run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "variant": args.variant,
        "dim": dim,
        "depth": 12,
        "heads": heads,
        "kernel_size": kernel_size,
        "parameters": model.parameter_count(),
        "paper_target_top1": 81.0 if (dim, heads, kernel_size) == (384, 384, 15) else None,
        "micro_batch_size": args.micro_batch_size,
        "effective_batch_size": args.effective_batch_size,
        "base_lr": base_lr,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    (args.run_dir / "config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))

    stop = False
    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        seen = 0
        loss_sum = 0.0
        for batch_index, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            mixed_images, mixed_targets = mixup(images, targets)
            with autocast_context(device, args.amp):
                logits = model(mixed_images)
                loss = soft_target_loss(logits, mixed_targets)
            scaler.scale(loss / accumulation_steps).backward()
            seen += targets.numel()
            loss_sum += float(loss.detach()) * targets.numel()

            should_step = (
                (batch_index + 1) % accumulation_steps == 0
                or batch_index + 1 == len(train_loader)
            )
            if not should_step:
                continue
            learning_rate = lr_at_step(
                optimizer_step,
                base_lr=base_lr,
                min_lr=args.min_learning_rate,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1

            if optimizer_step % args.log_every == 0:
                record = {
                    "epoch": epoch + 1,
                    "step": optimizer_step,
                    "loss": loss_sum / seen,
                    "lr": learning_rate,
                    "images_per_second": seen / (time.perf_counter() - started),
                }
                print(json.dumps(record))
            if args.max_steps is not None and optimizer_step >= args.max_steps:
                stop = True
                break

        if stop:
            break
        validation = evaluate(model, validation_loader, device, args.amp)
        print(json.dumps({"epoch": epoch + 1, **validation}))
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "optimizer_step": optimizer_step,
            "best_top1": max(best_top1, validation["top1"]),
            "metadata": metadata,
        }
        save_checkpoint(args.run_dir / "last.pt", payload)
        if validation["top1"] > best_top1:
            best_top1 = validation["top1"]
            save_checkpoint(args.run_dir / "best.pt", payload)


if __name__ == "__main__":
    main()
