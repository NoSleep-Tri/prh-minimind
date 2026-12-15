"""Train a compact bilingual (Vietnamese-English) BPE tokenizer."""

import argparse
import sys
from pathlib import Path
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
]


def train_bpe_tokenizer(
    texts: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = 24576,
    min_frequency: int = 2,
) -> PreTrainedTokenizerFast:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<|pad|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<|pad|>",
        bos_token="<|bos|>",
        eos_token="<|eos|>",
        unk_token="<|pad|>",
        additional_special_tokens=["<|system|>", "<|user|>", "<|assistant|>"],
    )
    fast_tok.save_pretrained(str(output_dir))
    return fast_tok


def iter_hf_bilingual_texts(max_samples: int = 200_000) -> Iterable[str]:
    from datasets import load_dataset

    count = 0
    # 1. Parallel Vi-En pairs (gives balanced Vi + En vocabulary)
    try:
        ds = load_dataset("Helsinki-NLP/opus-100", "en-vi", split="train", streaming=True)
        for row in ds:
            tr = row.get("translation", {})
            if "en" in tr and "vi" in tr:
                yield tr["vi"]
                yield tr["en"]
                count += 2
                if count >= max_samples:
                    return
    except Exception as exc:
        print(f"[tokenizer] Warning: opus-100 unavailable ({exc}), trying wikipedia...")

    # 2. Wikipedia Vi & En fallback / supplement
    for lang in ("20231101.vi", "20231101.en"):
        try:
            ds = load_dataset("wikimedia/wikipedia", lang, split="train", streaming=True)
            for row in ds:
                text = row.get("text", "").strip()
                if text:
                    yield text[:4000]
                    count += 1
                    if count >= max_samples:
                        return
        except Exception as exc:
            print(f"[tokenizer] Warning: wikipedia {lang} failed ({exc})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Vi-En BPE Tokenizer")
    parser.add_argument("--output_dir", type=str, default="outputs/tokenizer")
    parser.add_argument("--vocab_size", type=int, default=24576)
    parser.add_argument("--max_samples", type=int, default=200_000)
    parser.add_argument("--input_file", type=str, default=None, help="Optional local .txt file")
    args = parser.parse_args()

    if args.input_file:
        def _file_iter():
            with open(args.input_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield line
        texts = _file_iter()
    else:
        texts = iter_hf_bilingual_texts(max_samples=args.max_samples)

    tok = train_bpe_tokenizer(texts, args.output_dir, vocab_size=args.vocab_size)
    print(f"Saved tokenizer (vocab={len(tok)}) to {args.output_dir}")


if __name__ == "__main__":
    main()
