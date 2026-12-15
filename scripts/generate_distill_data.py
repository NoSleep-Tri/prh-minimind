"""Generate clean Sequence-Level Knowledge Distillation data from a strong open Teacher LLM.

Reads prompts from an SFT JSONL (e.g. ``sft.jsonl``) and generates crisp,
high-quality bilingual responses using a teacher model such as
``Qwen/Qwen2.5-1.5B-Instruct`` (works across any student tokenizer).
"""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def detect_device() -> tuple[torch.device, torch.dtype, str]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype, "cuda"
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        acc = torch.accelerator.current_accelerator()
        if acc is not None and acc.type == "tpu":
            return torch.device("tpu"), torch.bfloat16, "tpu"
    return torch.device("cpu"), torch.float32, "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Teacher Distillation JSONL")
    parser.add_argument("--prompts_jsonl", type=str, required=True)
    parser.add_argument("--out_jsonl", type=str, required=True)
    parser.add_argument("--teacher_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    args = parser.parse_args()

    device, dtype, backend = detect_device()
    print(f"[distill-gen] Teacher={args.teacher_model} | device={device} ({backend}) | dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(args.teacher_model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(args.teacher_model, torch_dtype=dtype).to(device).eval()

    prompts: list[dict[str, str]] = []
    with open(args.prompts_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("prompt"):
                prompts.append(row)
            if len(prompts) >= args.max_samples:
                break

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing = 0
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            existing = sum(1 for _ in f)
        if existing > 0:
            print(f"[distill-gen] Resuming from {existing} existing samples...")
            prompts = prompts[existing:]

    sys_msg = "Bạn là trợ lý AI song ngữ Việt-Anh thông minh, trả lời chính xác, tự nhiên và súc tích."
    mode = "a" if existing > 0 else "w"
    written = existing

    with open(out_path, mode, encoding="utf-8") as out_f, torch.no_grad():
        for start in tqdm(range(0, len(prompts), args.batch_size), desc="Distill Gen"):
            batch_rows = prompts[start : start + args.batch_size]
            formatted = []
            for row in batch_rows:
                messages = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": row["prompt"]},
                ]
                formatted.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

            enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for i, row in enumerate(batch_rows):
                resp = tok.decode(gen[i, prompt_len:], skip_special_tokens=True).strip()
                if resp:
                    out_f.write(
                        json.dumps(
                            {"system": sys_msg, "prompt": row["prompt"], "response": resp},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    written += 1
            out_f.flush()
            if backend == "tpu":
                torch.accelerator.synchronize()

    print(f"[distill-gen] Total written: {written} -> {out_path}")


if __name__ == "__main__":
    main()
