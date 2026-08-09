"""训练论文对齐的 CIFAR-10 / Enwik8 AFT-local 自回归模型（论文 Section 5.1/5.2）。

职责：
- 用 preset 加载论文配置（configs.py），支持显式覆盖做轻量验证；
- 数据、模型、优化器、warmup + inverse-square-root 学习率、梯度累积、
  BF16/FP16 AMP、验证、日志、可恢复检查点一整套训练管线；
- 论文规定 batch=128、LR=3e-3、weight decay 只作用于 Linear 权重；
- --benchmark / --synthetic-data 只用于 GPU 吞吐/显存基准，
  --max-steps 用于冒烟测试，都不能当作论文最终质量结果。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .aft import AFTAutoregressiveModel
from .configs import PAPER_PRESETS, PAPER_TARGETS, ExperimentConfig
from .data import (
    CIFAR10Autoregressive,
    Enwik8Autoregressive,
    SyntheticAutoregressive,
)


def parse_args() -> argparse.Namespace:
    """命令行参数。预设之外的参数都是显式覆盖，保证 saved config 可见。"""
    parser = argparse.ArgumentParser(
        description="Faithful reproduction of AFT autoregressive experiments"
    )
    # preset 决定论文配置；--data-dir/--run-dir 指定数据与输出位置。
    parser.add_argument("--preset", choices=sorted(PAPER_PRESETS), required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=Path("runs"))
    # micro-batch 只影响显存和吞吐；effective-batch 才是论文的 batch（默认 128），
    # 两者相除得到梯度累积步数。
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--effective-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    # BF16 是默认 AMP；FP16 需要 GradScaler，BF16 不需要。
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="recompute blocks during backward to reduce activation memory",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every-epochs", type=int, default=1)
    # 冒烟/基准运行时限制验证 batch 数，节省时间。
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        default=None,
        help="limit validation batches for smoke/throughput runs",
    )
    # max-steps 限制优化器步数；benchmark 跳过验证和检查点只报吞吐。
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="skip validation/checkpoints and report throughput at --max-steps",
    )
    parser.add_argument(
        "--synthetic-data",
        action="store_true",
        help="use shape-faithful deterministic tokens for throughput tests only",
    )
    # Overrides are intentionally explicit so the paper preset remains visible
    # in every saved config while lightweight smoke tests are easy to run.
    # 覆盖项故意显式列出，让轻量测试不会隐藏预设本身。
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--window-size", type=int, default=None)
    parser.add_argument("--position-dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument(
        "--aft-type",
        choices=("local", "simple", "full"),
        default=None,
        help="override AFT variant; default comes from the paper preset",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """固定 Python/NumPy/PyTorch/CUDA 随机种子，保证结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_config(args: argparse.Namespace) -> ExperimentConfig:
    """以 preset 为基底，把命令行显式覆盖的字段替换进去。"""
    config = PAPER_PRESETS[args.preset]
    changes = {
        field: getattr(args, field)
        for field in (
            "depth",
            "dim",
            "seq_len",
            "window_size",
            "position_dim",
            "epochs",
            "warmup_steps",
            "aft_type",
        )
        if getattr(args, field) is not None
    }
    return replace(config, **changes)


def build_datasets(config: ExperimentConfig, data_dir: Path, *, synthetic: bool = False):
    """按任务构造 train/eval/test 数据集，并返回是否使用 BOS。

    - synthetic: 三个 split 共用同一个合成数据集（只测吞吐/显存）；
    - cifar10: 官方 tar.gz 读取，训练集增强、测试集不增强，返回独立 BOS；
    - enwik8: 90M/5M/5M 划分，不用 BOS。
    """
    if synthetic:
        use_bos = config.task == "cifar10"
        dataset = SyntheticAutoregressive(
            seq_len=config.seq_len, samples=4096, use_bos=use_bos
        )
        return dataset, dataset, dataset, use_bos
    if config.task == "cifar10":
        archive = data_dir / "cifar-10-python.tar.gz"
        train_set = CIFAR10Autoregressive(
            archive, train=True, augment=True
        )
        eval_set = CIFAR10Autoregressive(
            archive, train=False, augment=False
        )
        test_set = eval_set
        use_bos = True
    elif config.task == "enwik8":
        source = data_dir / "enwik8"
        train_set = Enwik8Autoregressive(
            source, split="train", seq_len=config.seq_len
        )
        eval_set = Enwik8Autoregressive(
            source, split="valid", seq_len=config.seq_len
        )
        test_set = Enwik8Autoregressive(
            source, split="test", seq_len=config.seq_len
        )
        use_bos = False
    else:
        raise ValueError(f"unknown task: {config.task}")
    return train_set, eval_set, test_set, use_bos


def build_optimizer(model: nn.Module, config: ExperimentConfig) -> torch.optim.Optimizer:
    """构造 AdamW，只对 Linear 权重施加 weight decay（论文 Section 5.1 原文：
    “a weight decay of 0.1 applied to all linear transformations weights”）。

    位置偏置 u/v、嵌入、LayerNorm 参数都不参与 weight decay。
    """

    decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Linear):
            # 记录 Linear 层权重参数的对象 id，用于分组。
            decay_ids.add(id(module.weight))

    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if id(parameter) in decay_ids else no_decay).append(parameter)

    # 两组参数用不同的 weight_decay，其他超参（lr/betas/eps）相同。
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def lr_multiplier(step: int, warmup_steps: int) -> float:
    """Vaswani 等人的标准 schedule：线性 warmup + inverse-square-root 衰减。

    step <= warmup_steps 时按 step/warmup_steps 线性升到 1；
    之后按 sqrt(warmup_steps/step) 衰减。论文只说“follow a standard warmup
    learning rate schedule as in [1]”，未披露步数，本项目取 4000。
    """

    step = max(1, step)
    if step <= warmup_steps:
        return step / warmup_steps
    return math.sqrt(warmup_steps / step)


def autocast_context(device: torch.device, amp: str):
    """按设备/选项返回 torch.autocast 上下文。

    - CPU 或 amp="none"：禁用 autocast；
    - bf16：bfloat16（无需 GradScaler）；
    - fp16：float16（配合 GradScaler 防梯度下溢）。
    """
    if device.type != "cuda" or amp == "none":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    amp: str,
    max_batches: int | None = None,
) -> dict[str, float]:
    """在 eval 模式下累计交叉熵损失，返回 nats、bits 和 token 数。

    bits = nats / ln(2)，与论文的 bpd/bpc 单位一致。
    max_batches 用于冒烟/基准运行，限制评估规模。
    """
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for batch_index, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast_context(device, amp):
            logits = model(inputs)
            loss = nn.functional.cross_entropy(
                logits.flatten(0, 1), targets.flatten(), reduction="sum"
            )
        loss_sum += float(loss)
        token_count += targets.numel()
        if max_batches is not None and batch_index + 1 >= max_batches:
            break
    nats = loss_sum / token_count
    return {"nats": nats, "bits": nats / math.log(2), "tokens": token_count}


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    epoch: int,
    optimizer_step: int,
    best_bits: float,
    config: ExperimentConfig,
    args: argparse.Namespace,
) -> None:
    """原子化保存检查点：先写临时文件再用 os.replace 覆盖，防止进程中断
    留下损坏的半截文件。除模型权重外还保存优化器/调度器状态、epoch、
    optimizer step、最佳指标和完整配置，支持无缝续训。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "optimizer_step": optimizer_step,
            "best_bits": best_bits,
            "config": config.to_dict(),
            "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        },
        temporary,
    )
    os.replace(temporary, path)


def append_jsonl(path: Path, record: dict) -> None:
    """以 JSONL 格式追加一条训练记录（每行一个 JSON，方便流式分析）。"""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    config = resolve_config(args)
    set_seed(args.seed)
    # 允许 cuDNN/tensor cores 使用更高精度的 matmul 算法（纯性能选项）。
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        # 清空峰值显存统计，让 config.json 里的峰值是本次运行的真实值。
        torch.cuda.reset_peak_memory_stats()

    # 数据/输出目录：默认数据在仓库 data/，输出在 <run-dir>/<preset>/。
    package_root = Path(__file__).resolve().parents[1]
    data_dir = args.data_dir or package_root / "data"
    run_dir = args.run_dir.resolve() / args.preset
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    # 有效 batch = 论文 batch（默认 128）；accumulation_steps 是梯度累积次数。
    effective_batch = args.effective_batch_size or config.batch_size
    if effective_batch % args.micro_batch_size:
        raise ValueError("effective batch size must be divisible by micro batch size")
    accumulation_steps = effective_batch // args.micro_batch_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 没有 CUDA 时 AMP 无意义；BF16 需要硬件支持。
    if device.type != "cuda" and args.amp != "none":
        args.amp = "none"
    if args.amp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("this GPU does not support bfloat16; use --amp fp16 or none")

    train_set, eval_set, test_set, use_bos = build_datasets(
        config, data_dir, synthetic=args.synthetic_data
    )
    # DataLoader 统一配置：micro-batch 进 GPU，多 worker 预取数据。
    common_loader = {
        "batch_size": args.micro_batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, drop_last=False, **common_loader)
    eval_loader = DataLoader(eval_set, shuffle=False, drop_last=False, **common_loader)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common_loader)

    # 自回归模型：词表 256（字节/子像素），CIFAR 用 BOS，Enwik8 不用。
    raw_model = AFTAutoregressiveModel(
        vocab_size=256,
        dim=config.dim,
        depth=config.depth,
        max_seq_len=config.seq_len,
        aft_type=config.aft_type,
        window_size=config.window_size,
        position_dim=config.position_dim,
        dropout=config.dropout,
        use_bos=use_bos,
        gradient_checkpointing=args.gradient_checkpointing,
    ).to(device)
    optimizer = build_optimizer(raw_model, config)
    # LambdaLR 把 lr_multiplier 乘到优化器初始学习率上。
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, config.warmup_steps)
    )
    # GradScaler 只在 FP16 下启用；BF16 无需缩放。
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda" and args.amp == "fp16")
    )

    # 从检查点恢复：恢复模型/优化器/调度器状态和训练位置。
    start_epoch = 0
    optimizer_step = 0
    best_bits = math.inf
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        optimizer_step = int(checkpoint["optimizer_step"])
        best_bits = float(checkpoint["best_bits"])

    # torch.compile 可选；raw_model 始终用于状态字典/优化器，保证兼容。
    model = torch.compile(raw_model) if args.compile else raw_model
    # 写 config.json：记录解析后的配置、设备、参数量、batch 和 AMP 细节，
    # 保证任何一次运行都可以被完整追溯。
    metadata = {
        "preset": args.preset,
        "paper_target": PAPER_TARGETS[args.preset],
        "resolved_config": config.to_dict(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "parameters": raw_model.parameter_count(),
        "micro_batch_size": args.micro_batch_size,
        "effective_batch_size": effective_batch,
        "accumulation_steps": accumulation_steps,
        "amp": args.amp,
        "gradient_checkpointing": args.gradient_checkpointing,
        "synthetic_data": args.synthetic_data,
    }
    (run_dir / "config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))

    stop_requested = False
    for epoch in range(start_epoch, config.epochs):
        # 训练阶段：每 epoch 重置梯度与统计。
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        epoch_tokens = 0
        epoch_started = time.perf_counter()

        for batch_index, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast_context(device, args.amp):
                logits = model(inputs)
                # 微批损失取均值；再除以累积步数，等价于有效 batch 的均值损失。
                loss = nn.functional.cross_entropy(
                    logits.flatten(0, 1), targets.flatten(), reduction="mean"
                )
                scaled_loss = loss / accumulation_steps
            scaler.scale(scaled_loss).backward()

            # 累计真实 token 级损失（用于日志里的 bpc），供吞吐统计。
            epoch_loss_sum += float(loss.detach()) * targets.numel()
            epoch_tokens += targets.numel()
            # 累积满 accumulation_steps 个微批，或到 epoch 末尾时，才做优化器步。
            should_step = (
                (batch_index + 1) % accumulation_steps == 0
                or batch_index + 1 == len(train_loader)
            )
            if not should_step:
                continue

            # FP16 需要先 unscale 再做梯度裁剪和 step；BF16 下为无害空操作。
            scaler.unscale_(optimizer)
            # 梯度裁剪（论文未披露，属于工程稳定性选择）。
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1

            if optimizer_step % args.log_every == 0:
                elapsed = time.perf_counter() - epoch_started
                record = {
                    "kind": "train",
                    "epoch": epoch + 1,
                    "optimizer_step": optimizer_step,
                    # 累计损失 / 累计 token / ln2 => bits per character。
                    "bits": epoch_loss_sum / epoch_tokens / math.log(2),
                    "lr": optimizer.param_groups[0]["lr"],
                    "tokens_per_second": epoch_tokens / elapsed,
                }
                if device.type == "cuda":
                    # 峰值显存（从进程启动到当前时刻的最大值）。
                    record["max_cuda_memory_gb"] = (
                        torch.cuda.max_memory_allocated() / 1024**3
                    )
                print(json.dumps(record, ensure_ascii=False))
                append_jsonl(metrics_path, record)

            if args.max_steps is not None and optimizer_step >= args.max_steps:
                stop_requested = True
                break

        train_bits = epoch_loss_sum / epoch_tokens / math.log(2)
        elapsed_seconds = time.perf_counter() - epoch_started
        # 每 epoch 的记录：训练 bpc、优化步数、耗时。
        epoch_record = {
            "kind": "epoch",
            "epoch": epoch + 1,
            "optimizer_step": optimizer_step,
            "train_bits": train_bits,
            "seconds": elapsed_seconds,
        }

        if args.benchmark:
            # 基准模式：跳过验证与检查点，只输出吞吐/显存，跑完即止。
            benchmark_record = {
                "kind": "benchmark",
                "epoch": epoch + 1,
                "optimizer_step": optimizer_step,
                "train_bits": train_bits,
                "seconds": elapsed_seconds,
                "tokens": epoch_tokens,
                "tokens_per_second": epoch_tokens / elapsed_seconds,
            }
            if device.type == "cuda":
                benchmark_record["max_cuda_memory_gb"] = (
                    torch.cuda.max_memory_allocated() / 1024**3
                )
            print(json.dumps(benchmark_record, ensure_ascii=False))
            append_jsonl(metrics_path, benchmark_record)
            if stop_requested:
                break
            continue

        # 按 eval_every_epochs 做验证；验证 bpc 更好则保存 best.pt。
        if (epoch + 1) % args.eval_every_epochs == 0 or stop_requested:
            validation = evaluate(
                model,
                eval_loader,
                device=device,
                amp=args.amp,
                max_batches=args.eval_max_batches,
            )
            epoch_record["validation_bits"] = validation["bits"]
            if validation["bits"] < best_bits:
                best_bits = validation["bits"]
                save_checkpoint(
                    run_dir / "best.pt",
                    model=raw_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    optimizer_step=optimizer_step,
                    best_bits=best_bits,
                    config=config,
                    args=args,
                )

        print(json.dumps(epoch_record, ensure_ascii=False))
        append_jsonl(metrics_path, epoch_record)
        # 每个 epoch 都保存 last.pt，保证随时可续训。
        save_checkpoint(
            run_dir / "last.pt",
            model=raw_model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            optimizer_step=optimizer_step,
            best_bits=best_bits,
            config=config,
            args=args,
        )
        if stop_requested:
            break

    # A max-step smoke test intentionally stops before a meaningful test-set
    # measurement; complete runs report the untouched Enwik8 test split here.
    # max-steps 冒烟运行不会产出有意义的测试集指标；完整训练才在最后
    # 对从未参与调参的测试集做一次评估并记录。
    if not stop_requested:
        test_metrics = evaluate(model, test_loader, device=device, amp=args.amp)
        result = {
            "kind": "test",
            "optimizer_step": optimizer_step,
            "test_bits": test_metrics["bits"],
            "paper_target": PAPER_TARGETS[args.preset],
        }
        print(json.dumps(result, ensure_ascii=False))
        append_jsonl(metrics_path, result)


if __name__ == "__main__":
    main()
