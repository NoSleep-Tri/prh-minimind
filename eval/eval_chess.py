"""Evaluate MiniMind-PRH on Chess style prediction (FEN -> move_uci) and Chess PRH Retrieval."""

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chess
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from eval.eval_model import evaluate_retrieval
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH
from scripts.prepare_chess_data import CHESS_SYSTEM_PROMPT, format_chess_prompt


def _extract_fen_from_prompt(prompt: str) -> str | None:
    for line in prompt.splitlines():
        if line.startswith("FEN: "):
            return line[5:].strip()
    return None


@torch.no_grad()
def predict_chess_move(
    model: MiniMindPRH,
    tok,
    board: chess.Board,
    device: torch.device,
    eco: str = "",
    include_legal: bool = True,
) -> tuple[str, list[tuple[str, float]]]:
    """Generate a move greedily and also rank all legal moves by log-likelihood."""
    prompt_body = format_chess_prompt(board, eco=eco, include_legal=include_legal)
    full_prompt = f"<|bos|><|system|>{CHESS_SYSTEM_PROMPT}<|user|>{prompt_body}<|assistant|>"
    prompt_ids = tok(full_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)

    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=8,
        temperature=0.0,
        repetition_penalty=1.0,
    )
    gen_text = tok.decode(out_ids[0, prompt_ids.shape[1] :], skip_special_tokens=True).strip()
    gen_parts = gen_text.split()
    gen_move = gen_parts[0] if gen_parts else ""

    legal_moves = sorted(m.uci() for m in board.legal_moves)
    if not legal_moves:
        return gen_move, []

    eos = tok.eos_token or ""
    p_len = prompt_ids.shape[1]
    cand_seqs = [
        tok(f"{full_prompt}{uci}{eos}", add_special_tokens=False)["input_ids"]
        for uci in legal_moves
    ]
    max_seq = max(len(s) for s in cand_seqs)
    pad_id = tok.pad_token_id or 0
    batch_ids = torch.full((len(cand_seqs), max_seq), pad_id, dtype=torch.long, device=device)
    batch_mask = torch.zeros((len(cand_seqs), max_seq), dtype=torch.long, device=device)
    for i, seq in enumerate(cand_seqs):
        batch_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        batch_mask[i, : len(seq)] = 1

    logits = model(batch_ids, attention_mask=batch_mask)["logits"].float()
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)

    scored: list[tuple[str, float]] = []
    for i, (uci, seq) in enumerate(zip(legal_moves, cand_seqs)):
        # Score tokens belonging to move + eos (positions p_len .. len(seq)-1)
        target_pos = range(max(p_len - 1, 0), len(seq) - 1)
        score = sum(log_probs[i, pos, seq[pos + 1]].item() for pos in target_pos)
        scored.append((uci, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return gen_move, scored


def evaluate_chess_split(
    model: MiniMindPRH,
    tok,
    val_jsonl: str | Path,
    device: torch.device,
    max_samples: int = 200,
    include_legal: bool = True,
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
        return {"n": 0.0, "gen_legal": 0.0, "gen_top1": 0.0, "ranked_top1": 0.0, "ranked_top3": 0.0}

    gen_legal = 0
    gen_top1 = 0
    ranked_top1 = 0
    ranked_top3 = 0

    for row in rows:
        fen = _extract_fen_from_prompt(row["prompt"])
        if not fen:
            continue
        board = chess.Board(fen)
        eco = ""
        for line in row["prompt"].splitlines():
            if line.startswith("ECO: "):
                eco = line[5:].strip()
                break
        target = row["response"].strip()
        legal_set = {m.uci() for m in board.legal_moves}

        gen_move, ranked = predict_chess_move(
            model, tok, board, device, eco=eco, include_legal=include_legal
        )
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MiniMind-PRH Chess Style")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--val_jsonl", type=str, default=None)
    parser.add_argument("--pairs_jsonl", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--no_legal_hint", action="store_true")
    parser.add_argument("--fen", type=str, default=None, help="Optional single FEN to predict")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
            f"RankedTop3={res['ranked_top3']*100:.1f}%"
        )

    # Demo against White opening 1. e4 (Tribui27 favorite: Scandinavian 1... d5!)
    demo_fen = args.fen or "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
    board = chess.Board(demo_fen)
    gen_move, ranked = predict_chess_move(model, tok, board, device, include_legal=include_legal)
    print(f"\n[FEN]: {demo_fen}")
    print(f"[Greedy Move]: {gen_move}")
    print(f"[Top-5 Legal]: {[(m, round(s, 3)) for m, s in ranked[:5]]}")


if __name__ == "__main__":
    main()
