"""Joint Pretraining: Causal NTP + Good-View LeJEPA + SIGReg on MiniMind-PRH (CUDA GPU & TPU XLA)."""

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
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data.good_views import GoodViewPairDataset, MonolingualDataset
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH


def detect_device_and_dtype() -> tuple[torch.device, torch.dtype, str, bool]:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype, name, False
    try:
        import torch_xla.core.xla_model as xm

        dev = xm.xla_device()
        if "xla" in str(dev).lower():
            return dev, torch.bfloat16, f"TPU ({dev})", True
    except Exception:
        pass
    return torch.device("cpu"), torch.float32, "CPU", False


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
    is_xla: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": config.__dict__,
    }
    if is_xla:
        import torch_xla.core.xla_model as xm

        xm.save(payload, str(path))
    else:
        torch.save(payload, path)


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
    parser.add_argument("--inv_weight", type=float, default=1.0)
    parser.add_argument("--sigreg_weight", type=float, default=0.05)
    parser.add_argument("--mono_ratio", type=float, default=0.25, help="Fraction of steps using monolingual corpus")
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device, dtype, hw_name, is_xla = detect_device_and_dtype()
    print(f"[pretrain] Hardware: {hw_name} | device={device} | dtype={dtype} | xla={is_xla}")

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

    num_workers = 0 if is_xla else 2
    pairs_ds = GoodViewPairDataset(args.pairs_jsonl, tok, max_len=args.max_len)
    pairs_loader = DataLoader(
        pairs_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_workers
    )
    pairs_iter = iter(pairs_loader)

    mono_iter = None
    mono_loader = None
    if args.mono_jsonl and Path(args.mono_jsonl).exists():
        mono_ds = MonolingualDataset(args.mono_jsonl, tok, max_len=args.max_len)
        if len(mono_ds) >= args.batch_size:
            mono_loader = DataLoader(
                mono_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_workers
            )
            mono_iter = iter(mono_loader)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_cuda_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    start_step = 0
    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.to(device)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"[pretrain] Resumed from step {start_step}")

    def autocast_ctx():
        if device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=dtype)
        if is_xla:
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

        for micro in range(args.grad_accum):
            use_mono = mono_iter is not None and ((step + micro) % 4 == 0) and (args.mono_ratio > 0)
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

            last_out = out
            last_is_mono = use_mono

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

        if (step + 1) % args.log_every == 0 or step == start_step:
            dt = time.time() - t0
            loss_val = last_out["loss"].item()
            ntp_val = last_out["ntp_loss"].item()
            inv_val = 0.0 if last_is_mono else last_out["inv_loss"].item()
            sr_val = last_out["sigreg_loss"].item()
            print(
                f"step {step+1}/{args.total_steps} | loss={loss_val:.4f} "
                f"(ntp={ntp_val:.4f}, inv={inv_val:.4f}, sigreg={sr_val:.4f}) "
                f"| lr={lr:.2e} | {dt:.1f}s"
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.total_steps:
            save_checkpoint(latest_ckpt, model, optimizer, step + 1, config, is_xla=is_xla)
            print(f"[pretrain] Saved checkpoint at step {step+1}")


if __name__ == "__main__":
    main()
