"""Datasets and HuggingFace preparation utilities for Good-View JEPA + NTP + SFT."""

import json
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset


class GoodViewPairDataset(Dataset):
    """Dataset of good-view text pairs (e.g., Vi-En translations or paraphrases).

    Each line in the JSONL file should contain ``{"view1": "...", "view2": "..."}``.
    """

    def __init__(self, jsonl_path: str | Path, tokenizer, max_len: int = 256):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pairs: list[tuple[str, str]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                v1, v2 = row.get("view1", "").strip(), row.get("view2", "").strip()
                if v1 and v2:
                    self.pairs.append((v1, v2))

    def __len__(self) -> int:
        return len(self.pairs)

    def _encode(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        bos = self.tokenizer.bos_token or ""
        eos = self.tokenizer.eos_token or ""
        enc = self.tokenizer(
            f"{bos}{text}{eos}",
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        v1, v2 = self.pairs[idx]
        v1_ids, v1_mask = self._encode(v1)
        v2_ids, v2_mask = self._encode(v2)
        return {
            "view1_ids": v1_ids,
            "view1_mask": v1_mask,
            "view2_ids": v2_ids,
            "view2_mask": v2_mask,
        }


class MonolingualDataset(Dataset):
    """Dataset of monolingual documents for NTP + SIGReg regularization.

    Each line in the JSONL file should contain ``{"text": "..."}``.
    """

    def __init__(self, jsonl_path: str | Path, tokenizer, max_len: int = 512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.texts: list[str] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                text = json.loads(line).get("text", "").strip()
                if text:
                    self.texts.append(text)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        bos = self.tokenizer.bos_token or ""
        eos = self.tokenizer.eos_token or ""
        enc = self.tokenizer(
            f"{bos}{self.texts[idx]}{eos}",
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }


class SFTDataset(Dataset):
    """Chat / Instruction SFT dataset with loss masking on prompt tokens.

    Each JSONL line: ``{"prompt": "...", "response": "...", "system": "..."}`` (system optional).
    """

    def __init__(self, jsonl_path: str | Path, tokenizer, max_len: int = 512):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples: list[dict[str, str]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("prompt") and row.get("response"):
                    self.samples.append(row)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.samples[idx]
        sys_txt = row.get("system", "Bạn là trợ lý AI song ngữ Việt-Anh thông minh và ngắn gọn.")
        prompt_str = f"<|bos|><|system|>{sys_txt}<|user|>{row['prompt']}<|assistant|>"
        full_str = f"{prompt_str}{row['response']}<|eos|>"

        prompt_ids = self.tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        full_enc = self.tokenizer(
            full_str,
            add_special_tokens=False,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = full_enc["input_ids"].squeeze(0)
        attention_mask = full_enc["attention_mask"].squeeze(0)

        labels = input_ids.clone()
        prompt_len = min(len(prompt_ids), self.max_len)
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def prepare_colab_datasets(
    out_dir: str | Path,
    max_pairs: int = 300_000,
    max_mono: int = 100_000,
    max_sft: int = 50_000,
) -> dict[str, Path]:
    """Download & cache Vi-En Good-View pairs, monolingual corpus, and SFT data from HuggingFace."""
    from datasets import load_dataset

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = out_dir / "good_views.jsonl"
    mono_path = out_dir / "monolingual.jsonl"
    sft_path = out_dir / "sft.jsonl"

    if not pairs_path.exists():
        print(f"[data] Downloading up to {max_pairs} Vi-En good-view pairs...")
        ds = load_dataset("Helsinki-NLP/opus-100", "en-vi", split="train", streaming=True)
        written = 0
        with open(pairs_path, "w", encoding="utf-8") as f:
            for row in ds:
                tr = row.get("translation", {})
                en, vi = tr.get("en", "").strip(), tr.get("vi", "").strip()
                if len(en) >= 8 and len(vi) >= 8:
                    f.write(json.dumps({"view1": vi, "view2": en}, ensure_ascii=False) + "\n")
                    written += 1
                    if written >= max_pairs:
                        break
        print(f"[data] Wrote {written} pairs to {pairs_path}")

    if not mono_path.exists():
        print(f"[data] Downloading up to {max_mono} Vi/En monolingual docs...")
        written = 0
        with open(mono_path, "w", encoding="utf-8") as f:
            for lang in ("20231101.vi", "20231101.en"):
                try:
                    ds = load_dataset("wikimedia/wikipedia", lang, split="train", streaming=True)
                    per_lang = 0
                    for row in ds:
                        txt = row.get("text", "").strip()
                        if len(txt) >= 60:
                            f.write(json.dumps({"text": txt[:2000]}, ensure_ascii=False) + "\n")
                            written += 1
                            per_lang += 1
                            if per_lang >= max_mono // 2:
                                break
                except Exception as exc:
                    print(f"[data] Warning: {lang} skipped ({exc})")
        print(f"[data] Wrote {written} monolingual docs to {mono_path}")

    if not sft_path.exists():
        print(f"[data] Downloading up to {max_sft} SFT instruction pairs...")
        written = 0
        with open(sft_path, "w", encoding="utf-8") as f:
            for ds_name, q_key, a_key in [
                ("5CD-AI/Vietnamese-Alpaca", "instruction", "output"),
                ("tatsu-lab/alpaca", "instruction", "output"),
            ]:
                try:
                    ds = load_dataset(ds_name, split="train", streaming=True)
                    per_ds = 0
                    for row in ds:
                        q = (row.get(q_key) or "").strip()
                        inp = (row.get("input") or "").strip()
                        a = (row.get(a_key) or "").strip()
                        if inp:
                            q = f"{q}\n{inp}"
                        if q and a:
                            f.write(json.dumps({"prompt": q, "response": a}, ensure_ascii=False) + "\n")
                            written += 1
                            per_ds += 1
                            if per_ds >= max_sft // 2:
                                break
                except Exception as exc:
                    print(f"[data] Warning: {ds_name} skipped ({exc})")
        print(f"[data] Wrote {written} SFT samples to {sft_path}")

    return {"pairs": pairs_path, "mono": mono_path, "sft": sft_path}
