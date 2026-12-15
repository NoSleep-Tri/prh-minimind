"""Download & clean ready-made Claude (EN) + GPT-4 (VI) distillation datasets from HuggingFace.

Produces a compact ``distill_sft.jsonl`` tailored for lightweight models (max_len=512):
- Strips long ``<think>...</think>`` traces so answers fit cleanly inside 512 tokens.
- Filters out overly long responses, empty turns, and identity-bleed rows.
- Mixes ~50% Vietnamese (GPT-4 distilled) + ~50% English (Claude distilled).
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
IDENTITY_RE = re.compile(r"\b(as an ai developed by anthropic|i am claude|created by anthropic)\b", re.IGNORECASE)


def clean_response(text: str) -> str:
    """Strip <think> blocks and normalize whitespace."""
    text = THINK_RE.sub("", text or "")
    # Drop dangling unclosed <think> if truncated upstream
    if "<think>" in text.lower():
        text = re.split(r"<think>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    return text.strip()


def extract_pair_from_row(row: dict[str, Any], prefer_lang: str = "en") -> tuple[str, str] | None:
    """Extract a single (prompt, response) pair from common HF chat/instruct schemas."""
    # 1. Bilingual 5CD-AI/Vietnamese-alpaca-gpt4-gg-translated schema
    if prefer_lang == "vi" and "instruction_vi" in row and "output_vi" in row:
        q = (row.get("instruction_vi") or "").strip()
        inp = (row.get("input_vi") or "").strip()
        a = (row.get("output_vi") or "").strip()
        if inp:
            q = f"{q}\n{inp}"
        return (q, a) if (q and a) else None

    # 2. Messages / conversations list schema (OpenAI or ShareGPT style)
    conv = row.get("messages") or row.get("conversations")
    if isinstance(conv, list):
        user_msg, asst_msg = "", ""
        for turn in conv:
            if not isinstance(turn, dict):
                continue
            role = (turn.get("role") or turn.get("from") or "").lower()
            content = (turn.get("content") or turn.get("value") or "").strip()
            if role in ("user", "human") and not user_msg:
                user_msg = content
            elif role in ("assistant", "gpt", "model") and user_msg and not asst_msg:
                asst_msg = content
                break
        return (user_msg, asst_msg) if (user_msg and asst_msg) else None

    # 3. Standard Alpaca / prompt-response schema
    q = (row.get("prompt") or row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    a = (row.get("response") or row.get("output") or row.get("completion") or "").strip()
    if inp:
        q = f"{q}\n{inp}"
    return (q, a) if (q and a) else None


def is_valid_pair(prompt: str, response: str, max_prompt_chars: int = 600, max_resp_chars: int = 1200) -> bool:
    if not (8 <= len(prompt) <= max_prompt_chars):
        return False
    if not (20 <= len(response) <= max_resp_chars):
        return False
    if IDENTITY_RE.search(response):
        return False
    return True


def collect_from_sources(
    sources: list[str | tuple[str, str | None]],
    target_count: int,
    prefer_lang: str,
    max_prompt_chars: int,
    max_resp_chars: int,
) -> list[dict[str, str]]:
    from datasets import load_dataset

    sys_msg = "Bạn là trợ lý AI song ngữ Việt-Anh thông minh, trả lời chính xác, tự nhiên và súc tích."
    collected: list[dict[str, str]] = []

    for src in sources:
        if len(collected) >= target_count:
            break
        ds_name, cfg_name = src if isinstance(src, tuple) else (src, None)
        label = f"{ds_name} ({cfg_name})" if cfg_name else ds_name
        print(f"[distill-dl] Streaming {label} (need {target_count - len(collected)} more)...")
        try:
            ds = (
                load_dataset(ds_name, cfg_name, split="train", streaming=True)
                if cfg_name
                else load_dataset(ds_name, split="train", streaming=True)
            )
            added = 0
            scanned = 0
            for row in ds:
                scanned += 1
                pair = extract_pair_from_row(row, prefer_lang=prefer_lang)
                if not pair:
                    continue
                q, a = pair[0].strip(), clean_response(pair[1])
                if is_valid_pair(q, a, max_prompt_chars=max_prompt_chars, max_resp_chars=max_resp_chars):
                    collected.append({"system": sys_msg, "prompt": q, "response": a})
                    added += 1
                    if len(collected) >= target_count:
                        break
                # Avoid scanning forever if a dataset has mostly ultra-long CoT rows
                if scanned >= target_count * 12 and added == 0:
                    break
            print(f"[distill-dl] Collected {added} clean samples from {label}")
        except Exception as exc:
            print(f"[distill-dl] Warning: {label} skipped ({exc})")

    return collected


def build_translation_qa(pairs_jsonl: str | Path, max_samples: int = 10000) -> list[dict[str, str]]:
    """Turn clean Vi-En pairs into bilingual translation QA turns."""
    sys_msg = "Bạn là trợ lý AI song ngữ Việt-Anh thông minh, trả lời chính xác, tự nhiên và súc tích."
    rows: list[dict[str, str]] = []
    path = Path(pairs_jsonl)
    if not path.exists() or max_samples <= 0:
        return rows

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if len(rows) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            vi = (item.get("view1") or "").strip()
            en = (item.get("view2") or "").strip()
            if not (15 <= len(vi) <= 350 and 15 <= len(en) <= 350):
                continue
            if i % 2 == 0:
                rows.append({"system": sys_msg, "prompt": f"Translate to English: {vi}", "response": en})
            else:
                rows.append({"system": sys_msg, "prompt": f"Dịch sang tiếng Việt: {en}", "response": vi})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ready-made Claude/GPT-4 (VI+EN) distill dataset")
    parser.add_argument("--out_jsonl", type=str, required=True)
    parser.add_argument("--pairs_jsonl", type=str, default=None, help="Optional good_views.jsonl for Vi<->En translation QA")
    parser.add_argument("--max_vi", type=int, default=60000, help="Number of Vietnamese distilled samples")
    parser.add_argument("--max_en", type=int, default=60000, help="Number of English distilled samples")
    parser.add_argument("--max_trans", type=int, default=10000, help="Number of Vi<->En translation QA samples")
    parser.add_argument("--max_prompt_chars", type=int, default=600)
    parser.add_argument("--max_resp_chars", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    vi_sources: list[str | tuple[str, str | None]] = [
        "5CD-AI/Vietnamese-alpaca-gpt4-gg-translated",
        "Phuc-HugigFace/Vietnamese-SFT-Corpus-V2",
        "bkai-foundation-models/vi-alpaca",
        "5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca",
        "522H0134-NguyenNhatHuy/vietnamese-sft-10k",
        "5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated",
    ]
    en_sources: list[str | tuple[str, str | None]] = [
        "clzoro/Claude-Distills",
        ("nothingiisreal/Claude-3-Opus-Instruct-15K", "Instruct Data v1 - Merged"),
        "qsardor/Claude-Sonnet-Opus",
        ("HuggingFaceTB/smoltalk", "all"),
        "teknium/OpenHermes-2.5",
        "vicgalle/alpaca-gpt4",
    ]

    vi_rows = collect_from_sources(vi_sources, args.max_vi, "vi", args.max_prompt_chars, args.max_resp_chars)
    en_rows = collect_from_sources(en_sources, args.max_en, "en", args.max_prompt_chars, args.max_resp_chars)
    trans_rows = build_translation_qa(args.pairs_jsonl, args.max_trans) if args.pairs_jsonl else []

    all_rows = vi_rows + en_rows + trans_rows
    rng = random.Random(args.seed)
    rng.shuffle(all_rows)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[distill-dl] Saved {len(all_rows)} samples "
        f"(VI={len(vi_rows)}, EN={len(en_rows)}, TRANS={len(trans_rows)}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
