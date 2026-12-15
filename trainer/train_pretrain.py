"""Joint Pretraining: Causal NTP + Good-View LeJEPA + SIGReg on MiniMind-PRH."""

import argparse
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


def detect_device_and_dtype() -> tuple[torch.device, torch.dtype, str]:
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32, "CPU"
    name = torch.cuda.get_device_name(0)
    if torch.cuda.is_bf16_supported():
        return torch.device("cuda"), torch.bfloat16, name
    return torch.device("cuda"), torch.float16, name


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
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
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
    parser.add_argument("--inv_weight", type=float, default=1.0)
    parser.add_argument("--sigreg_weight", type=float, default=0.05)
    parser.add_argument("--mono_ratio", type=float, default=0.25, help="Fraction of steps using monolingual corpus")
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device, dtype, hw_name = detect_device_and_dtype()
    print(f"[pretrain] Hardware: {hw_name} | device={device} | dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    config = PRHMiniMindConfig.preset(args.preset)
    config.vocab_size = len(tok)
    config.pad_token_id = tok.pad_token_id or 0
    config.bos_token_id = tok.bos_token_id or 1
    config.eos_token_id = tok.eos_token_id or 2

    model = MiniMindPRH(config).to(device)
    print(f"[pretrain] Model params: {model.count_parameters() / 1e6:.2f}M")

    pairs_ds = GoodViewPairDataset(args.pairs_jsonl, tok, max_len=args.max_len)
    pairs_loader = DataLoader(pairs_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2)
    pairs_iter = iter(pairs_loader)

    mono_iter = None
    mono_loader = None
    if args.mono_jsonl and Path(args.mono_jsonl).exists():
        mono_ds = MonolingualDataset(args.mono_jsonl, tok, max_len=args.max_len)
        if len(mono_ds) >= args.batch_size:
            mono_loader = DataLoader(mono_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2)
            mono_iter = iter(mono_loader)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    start_step = 0
    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        print(f"[pretrain] Resumed from step {start_step}")

    model.train()
    t0 = time.time()
    for step in range(start_step, args.total_steps):
        lr = get_lr(step, args.warmup_steps, args.total_steps, args.lr, args.lr * 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        agg_loss, agg_ntp, agg_inv, agg_sr = 0.0, 0.0, 0.0, 0.0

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
                with torch.amp.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda")):
                    out = model.forward_monolingual(ids, mask, sigreg_weight=args.sigreg_weight * 0.5)
                    loss = out["loss"] / args.grad_accum
                agg_ntp += out["ntp_loss"].item() / args.grad_accum
                agg_sr += out["sigreg_loss"].item() / args.grad_accum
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
                with torch.amp.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda")):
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
                agg_ntp += out["ntp_loss"].item() / args.grad_accum
                agg_inv += out["inv_loss"].item() / args.grad_accum
                agg_sr += out["sigreg_loss"].item() / args.grad_accum

            scaler.scale(loss).backward()
            agg_loss += loss.item()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % args.log_every == 0 or step == start_step:
            dt = time.time() - t0
            print(
                f"step {step+1}/{args.total_steps} | loss={agg_loss:.4f} "
                f"(ntp={agg_ntp:.4f}, inv={agg_inv:.4f}, sigreg={agg_sr:.4f}) "
                f"| lr={lr:.2e} | {dt:.1f}s"
            )

        if (step + 1) % args.save_every == 0 or (step + 1) == args.total_steps:
            save_checkpoint(latest_ckpt, model, optimizer, step + 1, config)
            print(f"[pretrain] Saved checkpoint at step {step+1}")


if __name__ == "__main__":
    main()
