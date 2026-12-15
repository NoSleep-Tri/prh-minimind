"""Joint Pretraining: Causal NTP + Good-View LeJEPA + SIGReg on MiniMind-PRH (CUDA, torch_tpu, XLA, CPU)."""

import argparse
from contextlib import nullcontext
import math
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data.good_views import GoodViewPairDataset, MonolingualDataset
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH


def detect_device_and_dtype() -> tuple[torch.device, torch.dtype, str, str]:
    """Return (device, dtype, hw_name, backend) where backend in {'cuda', 'tpu', 'xla', 'cpu'}."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype, name, "cuda"

    try:
        import torch_tpu  # noqa: F401

        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            acc = torch.accelerator.current_accelerator()
            if acc is not None and acc.type == "tpu":
                return torch.device("tpu"), torch.bfloat16, "TPU (torch_tpu)", "tpu"
    except Exception:
        pass

    try:
        import torch_xla.core.xla_model as xm

        dev = xm.xla_device()
        if "xla" in str(dev).lower():
            return dev, torch.bfloat16, f"TPU ({dev})", "xla"
    except Exception:
        pass

    return torch.device("cpu"), torch.float32, "CPU", "cpu"


def get_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: Path,
    model: MiniMindPRH,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: PRHMiniMindConfig,
    backend: str = "cpu",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if backend == "xla":
        import torch_xla.core.xla_model as xm

        xm.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": config.__dict__,
            },
            str(path),
        )
    else:
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(
            {
                "model": cpu_state,
                "optimizer": optimizer.state_dict() if backend != "tpu" else {},
                "step": step,
                "config": config.__dict__,
            },
            path,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain MiniMind-PRH")
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--pairs_jsonl", type=str, required=True)
    parser.add_argument("--mono_jsonl", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="outputs/pretrain")
    parser.add_argument("--preset", type=str, default="64m", choices=["tiny_test", "64m", "80m"])
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--total_steps", type=int, default=5000)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ntp_weight", type=float, default=1.0)
    parser.add_argument("--inv_weight", type=float, default=15.0)
    parser.add_argument("--sigreg_weight", type=float, default=0.75)
    parser.add_argument("--mono_ratio", type=float, default=0.5, help="Fraction of steps using packed monolingual corpus")
    parser.add_argument("--no_pack", action="store_true", help="Disable sequence packing on monolingual dataset")
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reset_projector", action="store_true", help="Re-init PRH projector after resume (fix collapse)")
    args = parser.parse_args()

    device, dtype, hw_name, backend = detect_device_and_dtype()
    is_xla = backend == "xla"
    print(f"[pretrain] Hardware: {hw_name} | device={device} | dtype={dtype} | backend={backend}")

    xm = None
    if is_xla:
        import torch_xla.core.xla_model as xm  # type: ignore

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    config = PRHMiniMindConfig.preset(args.preset)
    config.vocab_size = len(tok)
    config.pad_token_id = tok.pad_token_id or 0
    config.bos_token_id = tok.bos_token_id or 1
    config.eos_token_id = tok.eos_token_id or 2

    model = MiniMindPRH(config).to(device)
    print(f"[pretrain] Model params: {model.count_parameters() / 1e6:.2f}M")

    # TPU runtimes (torch_tpu / torch_xla) must use num_workers=0 to avoid libtpu lockfile conflicts
    num_workers = 0 if backend in ("tpu", "xla") else 2
    pairs_ds = GoodViewPairDataset(args.pairs_jsonl, tok, max_len=args.max_len)
    pairs_loader = DataLoader(
        pairs_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_workers
    )
    pairs_iter = iter(pairs_loader)

    mono_iter = None
    mono_loader = None
    if args.mono_jsonl and Path(args.mono_jsonl).exists():
        mono_ds = MonolingualDataset(args.mono_jsonl, tok, max_len=args.max_len, pack=not args.no_pack)
        print(f"[pretrain] Monolingual chunks (pack={not args.no_pack}): {len(mono_ds)}")
        if len(mono_ds) >= args.batch_size:
            mono_loader = DataLoader(
                mono_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_workers
            )
            mono_iter = iter(mono_loader)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_cuda_scaler = backend == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    start_step = 0
    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
        model.to(device)
        if ckpt.get("optimizer"):
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"[pretrain] Resumed from step {start_step}")

    if args.reset_projector:
        # SIGReg has zero gradient at an exactly collapsed (all-zero) projection,
        # so a collapsed projector cannot recover by itself. Re-initialize it.
        with torch.no_grad():
            for module in model.prh_projector.modules():
                if isinstance(module, nn.Linear):
                    module.weight.normal_(mean=0.0, std=0.02)
                elif hasattr(module, "weight") and module.weight is not None and module.weight.dim() == 1:
                    module.weight.fill_(1.0)
        print("[pretrain] PRH projector re-initialized (--reset_projector)")

    def autocast_ctx():
        if backend == "cuda":
            return torch.amp.autocast("cuda", dtype=dtype)
        if backend == "xla":
            return torch.amp.autocast("xla", dtype=torch.bfloat16)
        return nullcontext()

    model.train()
    t0 = time.time()
    for step in range(start_step, args.total_steps):
        lr = get_lr(step, args.warmup_steps, args.total_steps, args.lr, args.lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        last_out = None
        last_is_mono = False
        is_log_step = (step + 1) % args.log_every == 0 or step == start_step
        n_mono = int(round(args.grad_accum * args.mono_ratio)) if mono_iter is not None else 0
        stats = {"mono_ntp": [], "pair_ntp": [], "inv": [], "sigreg": []}

        for micro in range(args.grad_accum):
            # Spread n_mono monolingual micro-batches evenly across grad_accum slots
            use_mono = n_mono > 0 and (micro * n_mono) // args.grad_accum != ((micro + 1) * n_mono) // args.grad_accum
            if use_mono:
                try:
                    batch = next(mono_iter)
                except StopIteration:
                    mono_iter = iter(mono_loader)
                    batch = next(mono_iter)
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                with autocast_ctx():
                    out = model.forward_monolingual(ids, mask, sigreg_weight=args.sigreg_weight * 0.5)
                    loss = out["loss"] / args.grad_accum
            else:
                try:
                    batch = next(pairs_iter)
                except StopIteration:
                    pairs_iter = iter(pairs_loader)
                    batch = next(pairs_iter)
                v1_ids = batch["view1_ids"].to(device)
                v1_mask = batch["view1_mask"].to(device)
                v2_ids = batch["view2_ids"].to(device)
                v2_mask = batch["view2_mask"].to(device)
                with autocast_ctx():
                    out = model.forward_good_views(
                        v1_ids,
                        v1_mask,
                        v2_ids,
                        v2_mask,
                        ntp_weight=args.ntp_weight,
                        inv_weight=args.inv_weight,
                        sigreg_weight=args.sigreg_weight,
                    )
                    loss = out["loss"] / args.grad_accum

            if use_cuda_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if is_xla and args.grad_accum > 1:
                xm.mark_step()
            elif backend == "tpu" and args.grad_accum > 1 and hasattr(torch, "accelerator"):
                torch.accelerator.synchronize()

            last_out = out
            last_is_mono = use_mono
            if is_log_step:
                if use_mono:
                    stats["mono_ntp"].append(out["ntp_loss"].item())
                else:
                    stats["pair_ntp"].append(out["ntp_loss"].item())
                    stats["inv"].append(out["inv_loss"].item())
                    stats["sigreg"].append(out["sigreg_loss"].item())

        if use_cuda_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        elif is_xla:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            xm.optimizer_step(optimizer, barrier=True)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if backend == "tpu" and hasattr(torch, "accelerator"):
                torch.accelerator.synchronize()

        if is_log_step:
            dt = time.time() - t0

            def _avg(xs: list[float]) -> float:
                return sum(xs) / len(xs) if xs else float("nan")

            print(
                f"step {step+1}/{args.total_steps} | "
                f"ntp_mono={_avg(stats['mono_ntp']):.4f} (n={len(stats['mono_ntp'])}) "
                f"ntp_pair={_avg(stats['pair_ntp']):.4f} (n={len(stats['pair_ntp'])}) | "
                f"inv={_avg(stats['inv']):.4f} sigreg={_avg(stats['sigreg']):.4f} "
                f"| lr={lr:.2e} | {dt:.1f}s"
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.total_steps:
            save_checkpoint(latest_ckpt, model, optimizer, step + 1, config, backend=backend)
            print(f"[pretrain] Saved checkpoint at step {step+1}")


if __name__ == "__main__":
    main()
