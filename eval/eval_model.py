"""Evaluate MiniMind-PRH: Cross-lingual Retrieval R@1/R@5, SIGReg isotropy, and Chat Generation."""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data.good_views import GoodViewPairDataset
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH
from model.prh_losses import sigreg_loss
from trainer.train_pretrain import detect_device_and_dtype


@torch.no_grad()
def evaluate_retrieval(
    model: MiniMindPRH,
    tok,
    pairs_jsonl: str,
    device: torch.device,
    max_samples: int = 500,
    max_len: int = 128,
) -> dict[str, float]:
    model.eval()
    ds = GoodViewPairDataset(pairs_jsonl, tok, max_len=max_len)
    if len(ds) > max_samples:
        ds.pairs = ds.pairs[:max_samples]
    loader = DataLoader(ds, batch_size=64, shuffle=False)

    z1_list, z2_list = [], []
    for batch in loader:
        out1 = model(batch["view1_ids"].to(device), attention_mask=batch["view1_mask"].to(device))
        out2 = model(batch["view2_ids"].to(device), attention_mask=batch["view2_mask"].to(device))
        z1_list.append(out1["proj"].float().cpu())
        z2_list.append(out2["proj"].float().cpu())

    z1 = torch.cat(z1_list, dim=0)
    z2 = torch.cat(z2_list, dim=0)
    sr = sigreg_loss(torch.cat([z1, z2], dim=0)).item()

    z1_n = F.normalize(z1, dim=-1)
    z2_n = F.normalize(z2, dim=-1)
    sim = z1_n @ z2_n.T  # [N, N]
    targets = torch.arange(sim.size(0))
    ranks = sim.argsort(dim=-1, descending=True)

    r1 = (ranks[:, 0] == targets).float().mean().item()
    r5 = (ranks[:, :5] == targets.unsqueeze(1)).any(dim=1).float().mean().item()
    return {"r_at_1": r1, "r_at_5": r5, "sigreg": sr, "n_pairs": float(sim.size(0))}


@torch.no_grad()
def chat_once(
    model: MiniMindPRH,
    tok,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 128,
    temperature: float = 0.5,
    repetition_penalty: float = 1.2,
) -> str:
    full_prompt = (
        f"<|bos|><|system|>Bạn là trợ lý AI song ngữ Việt-Anh thông minh, trả lời chính xác, tự nhiên và súc tích."
        f"<|user|>{prompt}<|assistant|>"
    )
    ids = tok(full_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    out_ids = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.9,
        repetition_penalty=repetition_penalty,
    )
    gen_ids = out_ids[0, ids.shape[1] :]
    return tok.decode(gen_ids, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MiniMind-PRH")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--pairs_jsonl", type=str, default=None)
    parser.add_argument("--prompt", type=str, default="Giải thích ngắn gọn Machine Learning là gì?")
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    args = parser.parse_args()

    device, _, hw_name, backend = detect_device_and_dtype()
    print(f"[eval] Hardware: {hw_name} | device={device} | backend={backend}")
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    config = PRHMiniMindConfig(**ckpt["config"])
    model = MiniMindPRH(config)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model = model.to(device).eval()

    if args.pairs_jsonl:
        metrics = evaluate_retrieval(model, tok, args.pairs_jsonl, device)
        print(f"[eval] Retrieval ({int(metrics['n_pairs'])} pairs): R@1={metrics['r_at_1']:.4f}, R@5={metrics['r_at_5']:.4f}, SIGReg={metrics['sigreg']:.4f}")

    reply = chat_once(
        model,
        tok,
        args.prompt,
        device,
        temperature=args.temperature,
        repetition_penalty=args.repetition_penalty,
    )
    print(f"\n[Prompt]: {args.prompt}\n[Reply]: {reply}")


if __name__ == "__main__":
    main()
