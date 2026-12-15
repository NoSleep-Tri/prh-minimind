"""Supervised Fine-Tuning (SFT) for MiniMind-PRH with prompt loss masking."""

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data.good_views import SFTDataset
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH
from trainer.train_pretrain import detect_device_and_dtype, get_lr, save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT MiniMind-PRH")
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--sft_jsonl", type=str, required=True)
    parser.add_argument("--init_from", type=str, required=True, help="Path to pretrained checkpoint (.pt)")
    parser.add_argument("--out_dir", type=str, default="outputs/sft")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sigreg_weight", type=float, default=0.01)
    parser.add_argument("--log_every", type=int, default=20)
    args = parser.parse_args()

    device, dtype, hw_name = detect_device_and_dtype()
    print(f"[sft] Hardware: {hw_name} | device={device} | dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
    config = PRHMiniMindConfig(**ckpt["config"])
    model = MiniMindPRH(config).to(device)
    model.load_state_dict(ckpt["model"])

    ds = SFTDataset(args.sft_jsonl, tok, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2)
    total_steps = max((len(loader) * args.epochs) // args.grad_accum, 1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")

    model.train()
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        for idx, batch in enumerate(loader):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = model.forward_monolingual(ids, mask, labels=labels, sigreg_weight=args.sigreg_weight)
                loss = out["loss"] / args.grad_accum
            scaler.scale(loss).backward()

            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(loader):
                lr = get_lr(step, max(total_steps // 10, 1), total_steps, args.lr, args.lr * 0.1)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % args.log_every == 0 or step == 1:
                    print(
                        f"epoch {epoch+1}/{args.epochs} step {step}/{total_steps} | "
                        f"loss={out['loss'].item():.4f} (ntp={out['ntp_loss'].item():.4f}, "
                        f"sigreg={out['sigreg_loss'].item():.4f}) | {time.time()-t0:.1f}s"
                    )

        save_checkpoint(out_dir / f"sft_epoch_{epoch+1}.pt", model, optimizer, step, config)

    save_checkpoint(out_dir / "latest.pt", model, optimizer, step, config)
    print(f"[sft] Finished! Saved final checkpoint to {out_dir / 'latest.pt'}")


if __name__ == "__main__":
    main()
