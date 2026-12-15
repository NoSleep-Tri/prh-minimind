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
    When ``pack=True`` (default), documents are concatenated with ``<|bos|>...<|eos|>``
    and sliced into dense, zero-padding chunks of ``max_len`` tokens (matching MiniMind).
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer,
        max_len: int = 512,
        pack: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pack = pack
        self.texts: list[str] = []
        self.chunks: list[list[int]] = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                text = json.loads(line).get("text", "").strip()
                if text:
                    self.texts.append(text)

        if self.pack and self.texts:
            bos_id = tokenizer.bos_token_id
            eos_id = tokenizer.eos_token_id
            buffer: list[int] = []
            for text in self.texts:
                ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                if not ids:
                    continue
                if bos_id is not None:
                    buffer.append(bos_id)
                buffer.extend(ids)
                if eos_id is not None:
                    buffer.append(eos_id)
                while len(buffer) >= self.max_len:
                    self.chunks.append(buffer[: self.max_len])
                    buffer = buffer[self.max_len :]
            if not self.chunks and buffer:
                self.chunks.append(buffer)

    def __len__(self) -> int:
        return len(self.chunks) if self.pack else len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.pack:
            ids = self.chunks[idx]
            if len(ids) < self.max_len:
                pad_id = self.tokenizer.pad_token_id or 0
                attn = [1] * len(ids) + [0] * (self.max_len - len(ids))
                ids = ids + [pad_id] * (self.max_len - len(ids))
            else:
                attn = [1] * self.max_len
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
            }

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


def _is_clean_pair(vi: str, en: str) -> bool:
    """Filter out noisy movie subtitles, fragments, and mismatched translation lengths."""
    if len(vi) < 25 or len(en) < 25:
        return False
    if vi.startswith("-") or en.startswith("-"):
        return False
    if "http://" in vi or "https://" in vi or "http://" in en or "https://" in en:
        return False
    ratio = max(len(vi), len(en)) / max(min(len(vi), len(en)), 1)
    if ratio > 2.2:
        return False
    return True


def prepare_colab_datasets(
    out_dir: str | Path,
    max_pairs: int = 300_000,
    max_mono: int = 200_000,
    max_sft: int = 60_000,
    force: bool = False,
) -> dict[str, Path]:
    """Download & cache clean Vi-En Good-View pairs, monolingual corpus, and SFT data from HuggingFace."""
    from datasets import load_dataset

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = out_dir / "good_views.jsonl"
    mono_path = out_dir / "monolingual.jsonl"
    sft_path = out_dir / "sft.jsonl"

    if force or not pairs_path.exists():
        print(f"[data] Downloading up to {max_pairs} clean Vi-En good-view pairs...")
        written = 0
        with open(pairs_path, "w", encoding="utf-8") as f:
            # Prefer clean MT dataset first, fall back to filtered OPUS-100
            for ds_name, cfg_name, mode in [
                ("ncduy/mt-en-vi", None, "flat"),
                ("Helsinki-NLP/opus-100", "en-vi", "translation"),
            ]:
                if written >= max_pairs:
                    break
                try:
                    ds = (
                        load_dataset(ds_name, cfg_name, split="train", streaming=True)
                        if cfg_name
                        else load_dataset(ds_name, split="train", streaming=True)
                    )
                    for row in ds:
                        if mode == "flat":
                            en = (row.get("en") or "").strip()
                            vi = (row.get("vi") or "").strip()
                        else:
                            tr = row.get("translation", {})
                            en, vi = (tr.get("en") or "").strip(), (tr.get("vi") or "").strip()
                        if _is_clean_pair(vi, en):
                            f.write(json.dumps({"view1": vi, "view2": en}, ensure_ascii=False) + "\n")
                            written += 1
                            if written >= max_pairs:
                                break
                except Exception as exc:
                    print(f"[data] Warning: {ds_name} skipped ({exc})")
        print(f"[data] Wrote {written} clean pairs to {pairs_path}")

    if force or not mono_path.exists():
        print(f"[data] Downloading up to {max_mono} clean Vi/En monolingual docs...")
        written = 0
        target_vi = max_mono // 2
        target_en = max_mono - target_vi
        with open(mono_path, "w", encoding="utf-8") as f:
            # Vietnamese Wikipedia (clean encyclopedic prose)
            try:
                ds_vi = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train", streaming=True)
                vi_count = 0
                for row in ds_vi:
                    txt = (row.get("text") or "").strip()
                    if len(txt) >= 120:
                        f.write(json.dumps({"text": txt[:4000]}, ensure_ascii=False) + "\n")
                        written += 1
                        vi_count += 1
                        if vi_count >= target_vi:
                            break
            except Exception as exc:
                print(f"[data] Warning: wikipedia vi skipped ({exc})")

            # English FineWeb-Edu (or Wikipedia fallback)
            en_count = 0
            for ds_name, cfg_name in [
                ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
                ("wikimedia/wikipedia", "20231101.en"),
            ]:
                if en_count >= target_en:
                    break
                try:
                    ds_en = load_dataset(ds_name, cfg_name, split="train", streaming=True)
                    for row in ds_en:
                        txt = (row.get("text") or "").strip()
                        if len(txt) >= 120:
                            f.write(json.dumps({"text": txt[:4000]}, ensure_ascii=False) + "\n")
                            written += 1
                            en_count += 1
                            if en_count >= target_en:
                                break
                except Exception as exc:
                    print(f"[data] Warning: {ds_name} skipped ({exc})")
        print(f"[data] Wrote {written} clean monolingual docs to {mono_path}")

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
