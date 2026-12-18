"""Evaluate MiniMind-PRH on Chess style (with adaptive <think>...</think>) and Chess PRH Retrieval."""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chess
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from eval.eval_model import evaluate_retrieval
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH
from scripts.prepare_chess_data import CHESS_SYSTEM_PROMPT, format_chess_prompt
from trainer.train_pretrain import detect_device_and_dtype

UCI_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b")
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)


def resolve_device(requested: str = "auto") -> tuple[torch.device, torch.dtype, str, str]:
    if requested == "cpu":
        return torch.device("cpu"), torch.float32, "CPU", "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype, torch.cuda.get_device_name(0), "cuda"
    device, dtype, hw_name, backend = detect_device_and_dtype()
    if requested == "tpu" and backend not in ("tpu", "xla"):
        raise RuntimeError(f"TPU requested but detected {hw_name} ({backend})")
    return device, dtype, hw_name, backend


def extract_think_and_move(raw_text: str) -> tuple[str, str]:
    """Extract (think_text, move_uci) from `<think>...</think>\\n<uci>` output."""
    text = (raw_text or "").strip()
    m_think = THINK_BLOCK_RE.search(text)
    think_text = m_think.group(1).strip() if m_think else ""
    after = text[m_think.end() :].strip() if m_think else text

    # Prefer UCI right after </think>; otherwise take last UCI token in text
    uci_matches = UCI_RE.findall(after) or UCI_RE.findall(text)
    move_uci = uci_matches[-1] if uci_matches else (after.split()[0] if after.split() else "")
    return think_text, move_uci


def _extract_fen_from_prompt(prompt: str) -> str | None:
    for line in prompt.splitlines():
        if line.startswith("FEN: "):
            return line[5:].strip()
    return None


def _pick_static_bucket(length: int, max_pos: int) -> int:
    for cand in (256, 384, 512, 768, 1024):
        if length <= cand <= max_pos:
            return cand
    return min(max(length, 1), max_pos)


def _score_candidates_prefix_kv(
    model: MiniMindPRH,
    cand_seqs: list[list[int]],
    legal_moves: list[str],
    start_pos: int,
    pad_id: int,
    device: torch.device,
    use_cuda_amp: bool,
    amp_dtype: torch.dtype,
    chunk_size: int = 32,
) -> list[tuple[str, float]]:
    common_len = min(len(s) for s in cand_seqs)
    for pos in range(common_len):
        t0 = cand_seqs[0][pos]
        if any(s[pos] != t0 for s in cand_seqs[1:]):
            common_len = pos
            break
    kv_len = min(common_len, start_pos)
    if kv_len < 1:
        return []

    prefix_head = torch.tensor([cand_seqs[0][:kv_len]], dtype=torch.long, device=device)
    if use_cuda_amp:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _, base_kvs = model.forward_with_cache(prefix_head, position_offset=0)
    else:
        _, base_kvs = model.forward_with_cache(prefix_head, position_offset=0)

    mask_dtype = amp_dtype if use_cuda_amp else next(model.parameters()).dtype
    scored: list[tuple[str, float]] = []

    for start in range(0, len(legal_moves), chunk_size):
        chunk_ucis = legal_moves[start : start + chunk_size]
        chunk_seqs = cand_seqs[start : start + chunk_size]
        tails = [s[kv_len:] for s in chunk_seqs]
        b_c = len(tails)
        max_tail = max(len(t) for t in tails)

        tail_ids = torch.full((b_c, max_tail), pad_id, dtype=torch.long, device=device)
        tail_mask = torch.zeros((b_c, max_tail), dtype=torch.long, device=device)
        for i, t in enumerate(tails):
            tail_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
            tail_mask[i, : len(t)] = 1

        past_zeros = torch.zeros((b_c, 1, max_tail, kv_len), dtype=mask_dtype, device=device)
        tail_causal = torch.triu(
            torch.full((max_tail, max_tail), float("-inf"), dtype=mask_dtype, device=device),
            diagonal=1,
        ).unsqueeze(0).unsqueeze(0)
        tail_pad = torch.where(tail_mask == 0, float("-inf"), 0.0).to(dtype=mask_dtype)
        tail_pad = tail_pad.unsqueeze(1).unsqueeze(2)
        attn_mask = torch.cat([past_zeros, tail_causal + tail_pad], dim=-1)

        exp_kvs = [(k.expand(b_c, -1, -1, -1), v.expand(b_c, -1, -1, -1)) for k, v in base_kvs]
        if use_cuda_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                tail_logits, _ = model.forward_with_cache(
                    tail_ids, past_key_values=exp_kvs, position_offset=kv_len, attn_mask=attn_mask
                )
        else:
            tail_logits, _ = model.forward_with_cache(
                tail_ids, past_key_values=exp_kvs, position_offset=kv_len, attn_mask=attn_mask
            )

        tail_log_probs = F.log_softmax(tail_logits.float(), dim=-1)
        for i, (uci, seq) in enumerate(zip(chunk_ucis, chunk_seqs)):
            score = 0.0
            for pos in range(start_pos, len(seq) - 1):
                score += tail_log_probs[i, pos - kv_len, seq[pos + 1]].item()
            scored.append((uci, score))

    return scored


@torch.no_grad()
def score_legal_moves(
    model: MiniMindPRH,
    tok,
    board: chess.Board,
    device: torch.device,
    think_text: str = "",
    eco: str = "",
    include_legal: bool = True,
    full_prompt: str | None = None,
) -> list[tuple[str, float]]:
    """Rank all legal moves conditioned on `think_text` using prefix-KV (CPU/CUDA) or static batches (TPU)."""
    legal_moves = sorted(m.uci() for m in board.legal_moves)
    if not legal_moves:
        return []

    if full_prompt is None:
        prompt_body = format_chess_prompt(board, eco=eco, include_legal=include_legal)
        full_prompt = f"<|bos|><|system|>{CHESS_SYSTEM_PROMPT}<|user|>{prompt_body}<|assistant|>"

    prefix = f"{full_prompt}<think>{think_text}</think>\n" if think_text else full_prompt
    prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    p_len = len(prefix_ids)
    eos = tok.eos_token or ""
    cand_seqs = [
        tok(f"{prefix}{uci}{eos}", add_special_tokens=False)["input_ids"]
        for uci in legal_moves
    ]
    start_pos = max(p_len - 1, 0)
    pad_id = tok.pad_token_id or 0
    is_tpu = device.type in ("tpu", "xla")
    use_cuda_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda_amp and torch.cuda.is_bf16_supported()) else torch.float16
    max_cand_len = max(len(s) for s in cand_seqs)

    # Fast prefix-KV path on CPU/CUDA (reuses prefix computation across all legal moves)
    if not is_tpu and max_cand_len <= model.config.max_position_embeddings:
        scored = _score_candidates_prefix_kv(
            model,
            cand_seqs,
            legal_moves,
            start_pos=start_pos,
            pad_id=pad_id,
            device=device,
            use_cuda_amp=use_cuda_amp,
            amp_dtype=amp_dtype,
        )
        if scored:
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored

    # Static-shape batched scoring path (TPU/XLA-friendly: chunk_size=32 halves TPU calls)
    chunk_size = 32 if (is_tpu or use_cuda_amp) else 8
    bucket_len = (
        _pick_static_bucket(max_cand_len, model.config.max_position_embeddings)
        if is_tpu
        else None
    )
    scored = []

    for start in range(0, len(legal_moves), chunk_size):
        chunk_ucis = legal_moves[start : start + chunk_size]
        chunk_seqs = cand_seqs[start : start + chunk_size]
        batch_b = chunk_size if is_tpu else len(chunk_seqs)
        max_seq = bucket_len if bucket_len is not None else max(len(s) for s in chunk_seqs)

        batch_ids = torch.full((batch_b, max_seq), pad_id, dtype=torch.long, device=device)
        batch_mask = torch.zeros((batch_b, max_seq), dtype=torch.long, device=device)
        for i, seq in enumerate(chunk_seqs):
            trimmed = seq[:max_seq]
            batch_ids[i, : len(trimmed)] = torch.tensor(trimmed, dtype=torch.long, device=device)
            batch_mask[i, : len(trimmed)] = 1

        if use_cuda_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(batch_ids, attention_mask=batch_mask)["logits"]
        else:
            logits = model(batch_ids, attention_mask=batch_mask)["logits"]

        # Only materialize log_softmax for the move + EOS positions (pull tiny tail to CPU on TPU)
        valid_end = min(max(len(s) for s in chunk_seqs), max_seq)
        slice_end = max(start_pos, valid_end - 1)
        tail_logits = logits[: len(chunk_ucis), start_pos:slice_end, :].float()
        if is_tpu:
            tail_logits = tail_logits.cpu()
        tail_log_probs = F.log_softmax(tail_logits, dim=-1)

        for i, (uci, seq) in enumerate(zip(chunk_ucis, chunk_seqs)):
            score = 0.0
            seq_end = min(len(seq), max_seq)
            for pos in range(start_pos, seq_end - 1):
                score += tail_log_probs[i, pos - start_pos, seq[pos + 1]].item()
            scored.append((uci, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


@torch.no_grad()
def predict_chess_move(
    model: MiniMindPRH,
    tok,
    board: chess.Board,
    device: torch.device,
    eco: str = "",
    include_legal: bool = True,
    max_new_tokens: int = 128,
) -> tuple[str, str, list[tuple[str, float]]]:
    """Generate `<think>...</think>\\n<uci>` greedily and rank legal moves conditioned on think trace."""
    prompt_body = format_chess_prompt(board, eco=eco, include_legal=include_legal)
    full_prompt = f"<|bos|><|system|>{CHESS_SYSTEM_PROMPT}<|user|>{prompt_body}<|assistant|>"
    prompt_ids = tok(full_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)

    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        repetition_penalty=1.05,
    )
    raw_gen = tok.decode(out_ids[0, prompt_ids.shape[1] :], skip_special_tokens=True).strip()
    think_text, gen_move = extract_think_and_move(raw_gen)

    ranked = score_legal_moves(
        model,
        tok,
        board,
        device,
        think_text=think_text,
        eco=eco,
        include_legal=include_legal,
        full_prompt=full_prompt,
    )
    return think_text, gen_move, ranked


def evaluate_chess_split(
    model: MiniMindPRH,
    tok,
    val_jsonl: str | Path,
    device: torch.device,
    max_samples: int = 120,
    include_legal: bool = True,
    show_progress: bool = True,
) -> dict[str, float]:
    rows = []
    with open(val_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if len(rows) >= max_samples:
                break

    total = len(rows)
    if total == 0:
        return {
            "n": 0.0,
            "gen_legal": 0.0,
            "gen_top1": 0.0,
            "ranked_top1": 0.0,
            "ranked_top3": 0.0,
            "think_rate": 0.0,
            "simple_think_chars": 0.0,
            "complex_think_chars": 0.0,
        }

    gen_legal = 0
    gen_top1 = 0
    ranked_top1 = 0
    ranked_top3 = 0
    think_ok = 0
    simple_lens: list[int] = []
    complex_lens: list[int] = []

    iterator = tqdm(rows, desc="[chess-eval] Val", unit="pos", disable=not show_progress)
    for row in iterator:
        fen = _extract_fen_from_prompt(row["prompt"])
        if not fen:
            continue
        board = chess.Board(fen)
        eco = ""
        for line in row["prompt"].splitlines():
            if line.startswith("ECO: "):
                eco = line[5:].strip()
                break
        _, target = extract_think_and_move(row["response"])
        legal_set = {m.uci() for m in board.legal_moves}

        think_text, gen_move, ranked = predict_chess_move(
            model, tok, board, device, eco=eco, include_legal=include_legal
        )
        if think_text:
            think_ok += 1
        if board.is_check() or sum(1 for m in board.legal_moves if board.is_capture(m)) >= 4:
            complex_lens.append(len(think_text))
        elif board.legal_moves.count() <= 16 or board.ply() <= 6:
            simple_lens.append(len(think_text))

        if gen_move in legal_set:
            gen_legal += 1
        if gen_move == target:
            gen_top1 += 1
        top3 = [m for m, _ in ranked[:3]]
        if top3 and top3[0] == target:
            ranked_top1 += 1
        if target in top3:
            ranked_top3 += 1

    return {
        "n": float(total),
        "gen_legal": gen_legal / total,
        "gen_top1": gen_top1 / total,
        "ranked_top1": ranked_top1 / total,
        "ranked_top3": ranked_top3 / total,
        "think_rate": think_ok / total,
        "simple_think_chars": (sum(simple_lens) / len(simple_lens)) if simple_lens else 0.0,
        "complex_think_chars": (sum(complex_lens) / len(complex_lens)) if complex_lens else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MiniMind-PRH Chess Style + Adaptive Thinking")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--val_jsonl", type=str, default=None)
    parser.add_argument("--pairs_jsonl", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=120)
    parser.add_argument("--no_legal_hint", action="store_true")
    parser.add_argument("--fen", type=str, default=None, help="Optional single FEN to predict")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    args = parser.parse_args()

    device, _, hw_name, backend = resolve_device(args.device)
    print(f"[chess-eval] Hardware: {hw_name} | device={device} | backend={backend}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    config = PRHMiniMindConfig(**ckpt["config"])
    model = MiniMindPRH(config)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model = model.to(device).eval()

    include_legal = not args.no_legal_hint

    if args.pairs_jsonl:
        m = evaluate_retrieval(model, tok, args.pairs_jsonl, device, max_samples=min(args.max_samples, 500))
        print(f"[chess-eval] PRH Retrieval: R@1={m['r_at_1']:.4f}, R@5={m['r_at_5']:.4f}, SIGReg={m['sigreg']:.4f}")

    if args.val_jsonl:
        res = evaluate_chess_split(model, tok, args.val_jsonl, device, max_samples=args.max_samples, include_legal=include_legal)
        print(
            f"[chess-eval] Val ({int(res['n'])} pos): "
            f"Legal={res['gen_legal']*100:.1f}% | "
            f"GenTop1={res['gen_top1']*100:.1f}% | "
            f"RankedTop1={res['ranked_top1']*100:.1f}% | "
            f"RankedTop3={res['ranked_top3']*100:.1f}% | "
            f"ThinkRate={res['think_rate']*100:.1f}% | "
            f"ThinkChars(Simple={res['simple_think_chars']:.0f}, Complex={res['complex_think_chars']:.0f})"
        )

    demos = (
        [("Custom FEN", args.fen, "")]
        if args.fen
        else [
            ("Simple Opening (1. e4)", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", "B01"),
            ("Complex Tactical (In Check / Captures)", "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8", "C50"),
        ]
    )
    for label, fen, eco in demos:
        board = chess.Board(fen)
        think_text, gen_move, ranked = predict_chess_move(model, tok, board, device, eco=eco, include_legal=include_legal)
        print(f"\n=== {label} ===")
        print(f"[FEN]: {fen}")
        print(f"[Think]: {think_text or '(none)'}")
        print(f"[Greedy Move]: {gen_move}")
        print(f"[Top-5 Legal]: {[(m, round(s, 3)) for m, s in ranked[:5]]}")


if __name__ == "__main__":
    main()
