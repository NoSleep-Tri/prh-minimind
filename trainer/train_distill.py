"""Knowledge Distillation for MiniMind-PRH (Sequence-Level KD + optional White-Box KL + PRH retention)."""

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data.good_views import GoodViewPairDataset, SFTDataset
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH
from trainer.train_pretrain import detect_device_and_dtype, get_lr, save_checkpoint


def distillation_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Token-level KL divergence on non-masked (-100) assistant positions."""
    shift_s = student_logits[:, :-1, :].float()
    shift_t = teacher_logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = (shift_labels != -100).float()

    log_p_s = F.log_softmax(shift_s / temperature, dim=-1)
    p_t = F.softmax(shift_t / temperature, dim=-1)
    kl_per_token = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (temperature ** 2)
    denom = mask.sum().clamp_min(1.0)
    return (kl_per_token * mask).sum() / denom


def main() -> None:
    parser = argparse.ArgumentParser(description="Knowledge Distillation for MiniMind-PRH")
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--distill_jsonl", type=str, required=True, help="Teacher-generated SFT/KD JSONL")
    parser.add_argument("--init_from", type=str, required=True, help="Student checkpoint (pretrain or SFT)")
    parser.add_argument("--teacher_ckpt", type=str, default=None, help="Optional same-vocab PRH-MiniMind teacher for white-box KL")
    parser.add_argument("--pairs_jsonl", type=str, default=None, help="Optional good-view pairs for PRH retention")
    parser.add_argument("--out_dir", type=str, default="outputs/distill")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--kl_alpha", type=float, default=0.5, help="Weight on white-box KL when --teacher_ckpt is set")
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--inv_weight", type=float, default=2.0)
    parser.add_argument("--sigreg_weight", type=float, default=0.10)
    parser.add_argument("--prh_every", type=int, default=8, help="Run PRH retention step every N optimizer steps")
    parser.add_argument("--save_every", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device, dtype, hw_name, backend = detect_device_and_dtype()
    is_xla = backend == "xla"
    print(f"[distill] Hardware: {hw_name} | device={device} | dtype={dtype} | backend={backend}")

    xm = None
    if is_xla:
        import torch_xla.core.xla_model as xm  # type: ignore

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
    config = PRHMiniMindConfig(**ckpt["config"])

    student = MiniMindPRH(config)
    student.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    if backend in ("tpu", "xla"):
        student = student.to(device)
    else:
        student = student.to(device=device, dtype=dtype)

    teacher = None
    if args.teacher_ckpt:
        t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
        t_cfg = PRHMiniMindConfig(**t_ckpt["config"])
        teacher = MiniMindPRH(t_cfg)
        teacher.load_state_dict({k: v.float() for k, v in t_ckpt["model"].items()})
        teacher = teacher.to(device=device, dtype=dtype if backend != "tpu" else torch.float32).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[distill] White-box teacher loaded ({teacher.count_parameters()/1e6:.2f}M params)")

    ds = SFTDataset(args.distill_jsonl, tok, max_len=args.max_len)
    num_workers = 0 if backend in ("tpu", "xla") else 2
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_workers)

    pairs_iter = None
    pairs_loader = None
    if args.pairs_jsonl and Path(args.pairs_jsonl).exists():
        pairs_ds = GoodViewPairDataset(args.pairs_jsonl, tok, max_len=min(args.max_len, 256))
        if len(pairs_ds) >= args.batch_size:
            pairs_loader = DataLoader(
                pairs_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_workers
            )
            pairs_iter = iter(pairs_loader)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    use_cuda_scaler = backend == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    global_step = 0
    latest_ckpt = out_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        r_ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict({k: v.float() for k, v in r_ckpt["model"].items()})
        if backend in ("tpu", "xla"):
            student = student.to(device)
        else:
            student = student.to(device=device, dtype=dtype)
        if r_ckpt.get("optimizer"):
            optimizer.load_state_dict(r_ckpt["optimizer"])
        global_step = int(r_ckpt.get("step", 0))
        print(f"[distill] Resumed from step {global_step}")

    student.train()
    accum = 0
    t0 = time.time()
    steps_per_epoch = max(len(loader) // args.grad_accum, 1)
    start_epoch = (global_step // steps_per_epoch) + 1
    skip_micro = (global_step % steps_per_epoch) * args.grad_accum

    for epoch in range(start_epoch, args.epochs + 1):
        for batch_idx, batch in enumerate(loader):
            if epoch == start_epoch and batch_idx < skip_micro:
                continue
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if backend == "cuda":
                with torch.amp.autocast("cuda", dtype=dtype):
                    out = student(input_ids, attention_mask=attention_mask, labels=labels)
                    ce_loss = out["loss"]
                    if teacher is not None:
                        with torch.no_grad():
                            t_out = teacher(input_ids, attention_mask=attention_mask)
                        kl = distillation_kl_loss(out["logits"], t_out["logits"], labels, args.temperature)
                        loss = (1.0 - args.kl_alpha) * ce_loss + args.kl_alpha * kl
                    else:
                        loss = ce_loss
                    scaled_loss = loss / args.grad_accum
                scaler.scale(scaled_loss).backward()
            else:
                out = student(input_ids, attention_mask=attention_mask, labels=labels)
                ce_loss = out["loss"]
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(input_ids, attention_mask=attention_mask)
                    kl = distillation_kl_loss(out["logits"], t_out["logits"], labels, args.temperature)
                    loss = (1.0 - args.kl_alpha) * ce_loss + args.kl_alpha * kl
                else:
                    loss = ce_loss
                (loss / args.grad_accum).backward()
                if backend == "tpu":
                    torch.accelerator.synchronize()

            accum += 1
            if accum < args.grad_accum:
                continue

            # Optional PRH Good-View retention step
            if pairs_iter is not None and (global_step + 1) % args.prh_every == 0:
                try:
                    p_batch = next(pairs_iter)
                except StopIteration:
                    pairs_iter = iter(pairs_loader)
                    p_batch = next(pairs_iter)
                v1_ids = p_batch["view1_ids"].to(device)
                v1_mask = p_batch["view1_mask"].to(device)
                v2_ids = p_batch["view2_ids"].to(device)
                v2_mask = p_batch["view2_mask"].to(device)
                prh_out = student.forward_good_views(
                    v1_ids, v1_mask, v2_ids, v2_mask,
                    ntp_weight=0.2, inv_weight=args.inv_weight, sigreg_weight=args.sigreg_weight,
                )
                (0.25 * prh_out["loss"]).backward()
                if backend == "tpu":
                    torch.accelerator.synchronize()

            if use_cuda_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)

            total_steps = max(steps_per_epoch * args.epochs, 1)
            cur_lr = get_lr(global_step, max(total_steps // 20, 1), total_steps, args.lr, args.lr * 0.1)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            if is_xla:
                xm.optimizer_step(optimizer)
                xm.mark_step()
            elif use_cuda_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
                if backend == "tpu":
                    torch.accelerator.synchronize()

            optimizer.zero_grad(set_to_none=True)
            accum = 0
            global_step += 1

            if global_step % 20 == 0 or global_step == 1:
                print(
                    f"[distill] epoch={epoch} step={global_step}/{total_steps} | "
                    f"loss={loss.item():.4f} (ce={ce_loss.item():.4f}) | lr={cur_lr:.2e} | {time.time() - t0:.1f}s"
                )
            if global_step % args.save_every == 0:
                save_checkpoint(out_dir / "latest.pt", student, optimizer, global_step, config, backend)

    save_checkpoint(out_dir / "latest.pt", student, optimizer, global_step, config, backend)
    print(f"[distill] Done! Saved {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
