"""Continuous Self-Play + Stockfish Teacher Reinforcement Learning for MiniMind-PRH Chess.

Combines:
1. Self-play & Stockfish-sparring game harvesting (static-shape TPU-safe generation).
2. Stockfish Teacher grading (multi-PV soft policy + refutation diagnosis + ACPL metrics).
3. Advantage-weighted adaptive <think> SFT updates + SimPO contrastive blunder-avoidance loss.
4. Rolling on-disk replay buffer + Tribui27/PRH anchor retention + `--rounds 0` infinite resume loop.
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chess
import chess.engine
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from data.good_views import GoodViewPairDataset
from eval.eval_chess import _extract_fen_from_prompt, extract_think_and_move, predict_chess_move
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH
from scripts.prepare_chess_data import (
    CHESS_SYSTEM_PROMPT,
    build_adaptive_think_response,
    format_chess_prompt,
)
from trainer.train_pretrain import detect_device_and_dtype, save_checkpoint


def find_stockfish(explicit_path: Optional[str] = None) -> str:
    """Locate a Stockfish binary across CLI flag, env var, PATH, and standard Colab paths."""
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(env_path)
    which_path = shutil.which("stockfish")
    if which_path:
        candidates.append(which_path)
    candidates.extend(
        [
            "/usr/games/stockfish",
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
            "/opt/homebrew/bin/stockfish",
        ]
    )
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError(
        "Không tìm thấy Stockfish binary. Trên Colab/Ubuntu hãy chạy: !apt-get install -y stockfish"
    )


class StockfishTeacher:
    """UCI Stockfish wrapper for grading student moves and playing sparring rounds."""

    def __init__(self, binary_path: str, threads: int = 2, hash_mb: int = 64):
        self.binary_path = binary_path
        self.engine = chess.engine.SimpleEngine.popen_uci(binary_path)
        self.engine.configure({"Threads": threads, "Hash": hash_mb})

    def close(self) -> None:
        try:
            self.engine.quit()
        except Exception:
            pass

    def _score_from_stm(self, info: dict[str, Any], turn: chess.Color) -> Optional[int]:
        score = info.get("score")
        if score is None:
            return None
        cp = score.white().score(mate_score=10000)
        if cp is None:
            return None
        return int(cp if turn == chess.WHITE else -cp)

    def evaluate_move(
        self,
        board: chess.Board,
        student_move: chess.Move,
        depth: int = 10,
        multipv: int = 3,
    ) -> dict[str, Any]:
        legal = list(board.legal_moves)
        mpv = max(1, min(multipv, len(legal)))
        infos = self.engine.analyse(board, chess.engine.Limit(depth=depth), multipv=mpv)
        if isinstance(infos, dict):
            infos = [infos]

        scored: list[tuple[chess.Move, int, list[chess.Move]]] = []
        for info in infos:
            pv = info.get("pv") or []
            if not pv:
                continue
            mv = pv[0]
            if mv not in board.legal_moves:
                continue
            cp = self._score_from_stm(info, board.turn)
            if cp is None:
                continue
            scored.append((mv, cp, pv))

        if not scored:
            return {
                "best_move": student_move,
                "best_cp": 0,
                "student_cp": 0,
                "cp_loss": 0,
                "multipv": [(student_move, 0)],
                "refutation_san": "",
            }

        best_move, best_cp, _ = scored[0]
        student_cp: Optional[int] = None
        refutation_san = ""

        for mv, cp, pv in scored:
            if mv == student_move:
                student_cp = cp
                if len(pv) >= 2:
                    b_after = board.copy(stack=False)
                    b_after.push(student_move)
                    if pv[1] in b_after.legal_moves:
                        refutation_san = b_after.san(pv[1])
                break

        if student_cp is None:
            s_info = self.engine.analyse(
                board,
                chess.engine.Limit(depth=max(depth - 2, 6)),
                root_moves=[student_move],
            )
            if isinstance(s_info, list):
                s_info = s_info[0] if s_info else {}
            student_cp = self._score_from_stm(s_info, board.turn)
            pv_s = s_info.get("pv") or []
            if len(pv_s) >= 2:
                b_after = board.copy(stack=False)
                b_after.push(student_move)
                if pv_s[1] in b_after.legal_moves:
                    refutation_san = b_after.san(pv_s[1])

        if student_cp is None:
            student_cp = best_cp

        clipped_best = max(-1000, min(1000, best_cp))
        clipped_stu = max(-1000, min(1000, student_cp))
        cp_loss = max(0, clipped_best - clipped_stu)
        return {
            "best_move": best_move,
            "best_cp": best_cp,
            "student_cp": student_cp,
            "cp_loss": cp_loss,
            "multipv": [(mv, cp) for mv, cp, _ in scored],
            "refutation_san": refutation_san,
        }

    def choose_sparring_move(
        self,
        board: chess.Board,
        depth: int = 4,
        skill_level: int = 4,
    ) -> chess.Move:
        try:
            self.engine.configure({"Skill Level": max(0, min(20, int(skill_level)))})
        except Exception:
            pass
        res = self.engine.play(board, chess.engine.Limit(depth=max(1, depth)))
        if res.move is not None and res.move in board.legal_moves:
            return res.move
        return next(iter(board.legal_moves))


def _fmt_cand(board: chess.Board, move: chess.Move) -> str:
    return f"{board.san(move)} ({move.uci()})"


def build_teacher_rl_sample(
    board: chess.Board,
    eco: str,
    student_move: chess.Move,
    eval_info: dict[str, Any],
    rng: random.Random,
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Synthesize (sft_record, optional_preference_pair) from Stockfish grading."""
    prompt = format_chess_prompt(board, eco=eco, include_legal=True, include_pieces=True)
    cp_loss = int(eval_info["cp_loss"])
    best_move: chess.Move = eval_info["best_move"]
    refutation_san = str(eval_info.get("refutation_san") or "")
    multipv: list[tuple[chess.Move, int]] = eval_info.get("multipv") or [(best_move, 0)]

    n_legal = board.legal_moves.count()
    n_caps = sum(1 for m in board.legal_moves if board.is_capture(m))
    best_str = _fmt_cand(board, best_move)
    stu_str = _fmt_cand(board, student_move)
    # Neutral <think> prefix for contrastive pairs so neither candidate move is spoiled before the move token
    neutral_think = f"Thế cờ cần chính xác ({n_legal} nước, {n_caps} đòn ăn). Đánh giá các nước hợp lệ."

    if cp_loss <= 25:
        response = build_adaptive_think_response(board, student_move, use_think=True)
        weight = 1.15
        pref_pair = None
    elif cp_loss < 120:
        # Soft multi-PV sampling among near-optimal teacher candidates
        chosen_move = best_move
        if len(multipv) >= 2 and (multipv[0][1] - multipv[1][1]) <= 35 and rng.random() < 0.25:
            chosen_move = multipv[1][0]
        chosen_str = _fmt_cand(board, chosen_move)
        think_body = (
            f"Thế cờ cần chính xác ({n_legal} nước, {n_caps} đòn ăn). "
            f"So sánh {chosen_str} và {stu_str}; chọn {chosen_str} tối ưu hơn."
        )
        response = f"<think>{think_body}</think>\n{chosen_move.uci()}"
        weight = 1.35
        pref_pair = (
            {
                "prompt": prompt,
                "system": CHESS_SYSTEM_PROMPT,
                "win_response": f"<think>{neutral_think}</think>\n{chosen_move.uci()}",
                "lose_response": f"<think>{neutral_think}</think>\n{student_move.uci()}",
                "cp_loss": cp_loss,
            }
            if cp_loss >= 60 and chosen_move != student_move
            else None
        )
    else:
        ref_txt = f" vì đối phương phản {refutation_san}" if refutation_san else ""
        think_body = (
            f"Thế cờ phức tạp ({n_legal} nước, {n_caps} đòn ăn). "
            f"Tránh {stu_str}{ref_txt} (mất ~{cp_loss / 100.0:.1f} điểm); "
            f"chọn {best_str} giữ thế cờ an toàn."
        )
        response = f"<think>{think_body}</think>\n{best_move.uci()}"
        weight = min(2.2, 1.45 + cp_loss / 400.0)
        pref_pair = (
            {
                "prompt": prompt,
                "system": CHESS_SYSTEM_PROMPT,
                "win_response": f"<think>{neutral_think}</think>\n{best_move.uci()}",
                "lose_response": f"<think>{neutral_think}</think>\n{student_move.uci()}",
                "cp_loss": cp_loss,
            }
            if best_move != student_move
            else None
        )

    sft_rec = {
        "prompt": prompt,
        "response": response,
        "system": CHESS_SYSTEM_PROMPT,
        "weight": round(float(weight), 3),
        "cp_loss": cp_loss,
    }
    return sft_rec, pref_pair


def _pack_prompt_and_response(
    tokenizer,
    sys_txt: str,
    prompt: str,
    response: str,
    max_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head_str = f"<|bos|><|system|>{sys_txt}<|user|>{prompt}"
    tag_ids = tokenizer("<|assistant|>", add_special_tokens=False)["input_ids"]
    head_ids = tokenizer(head_str, add_special_tokens=False)["input_ids"]
    resp_ids = tokenizer(f"{response}<|eos|>", add_special_tokens=False)["input_ids"]

    if len(resp_ids) > max_len - len(tag_ids) - 16:
        resp_ids = resp_ids[: max(max_len - len(tag_ids) - 16, 8)]
    max_head = max(max_len - len(tag_ids) - len(resp_ids), 0)
    prompt_ids = head_ids[:max_head] + tag_ids
    seq = (prompt_ids + resp_ids)[:max_len]

    pad_id = tokenizer.pad_token_id or 0
    pad_len = max_len - len(seq)
    input_ids = torch.tensor(seq + [pad_id] * pad_len, dtype=torch.long)
    attention_mask = torch.tensor([1] * len(seq) + [0] * pad_len, dtype=torch.long)

    labels = input_ids.clone()
    labels[: min(len(prompt_ids), max_len)] = -100
    labels[attention_mask == 0] = -100
    return input_ids, attention_mask, labels


class WeightedSFTDataset(Dataset):
    """SFT dataset with static-length padding and per-sample advantage weights."""

    def __init__(self, samples: list[dict[str, Any]], tokenizer, max_len: int = 512):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.samples[idx]
        sys_txt = row.get("system", CHESS_SYSTEM_PROMPT)
        input_ids, attention_mask, labels = _pack_prompt_and_response(
            self.tokenizer, sys_txt, row["prompt"], row["response"], self.max_len
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "weight": torch.tensor(float(row.get("weight", 1.0)), dtype=torch.float32),
        }


class PreferencePairDataset(Dataset):
    """Contrastive (win_move vs blunder_move) preference dataset sharing prompt + <think>."""

    def __init__(self, pairs: list[dict[str, Any]], tokenizer, max_len: int = 512):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.pairs[idx]
        sys_txt = row.get("system", CHESS_SYSTEM_PROMPT)
        w_ids, w_mask, w_lbl = _pack_prompt_and_response(
            self.tokenizer, sys_txt, row["prompt"], row["win_response"], self.max_len
        )
        l_ids, l_mask, l_lbl = _pack_prompt_and_response(
            self.tokenizer, sys_txt, row["prompt"], row["lose_response"], self.max_len
        )
        return {
            "win_ids": w_ids,
            "win_mask": w_mask,
            "win_labels": w_lbl,
            "lose_ids": l_ids,
            "lose_mask": l_mask,
            "lose_labels": l_lbl,
        }


def weighted_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    """Per-sample normalized cross-entropy weighted by RL advantage/mistake severity."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    bsz, seq_m1, vocab = shift_logits.shape
    per_tok = F.cross_entropy(
        shift_logits.reshape(-1, vocab),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, seq_m1)
    valid = (shift_labels != -100).float()
    per_sample = (per_tok * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
    w = sample_weights.float().to(per_sample.device)
    has_tokens = (valid.sum(dim=1) > 0).float()
    return (per_sample * w * has_tokens).sum() / (w * has_tokens).sum().clamp_min(1.0)


def preference_margin_loss(
    model: MiniMindPRH,
    win_ids: torch.Tensor,
    win_mask: torch.Tensor,
    win_labels: torch.Tensor,
    lose_ids: torch.Tensor,
    lose_mask: torch.Tensor,
    lose_labels: torch.Tensor,
    beta: float = 1.5,
) -> torch.Tensor:
    """Reference-free contrastive SimPO margin pushing teacher move above blunder move."""

    def _avg_suffix_logp(ids: torch.Tensor, mask: torch.Tensor, lbl: torch.Tensor, suffix_mask: torch.Tensor) -> torch.Tensor:
        out = model(ids, attention_mask=mask)
        shift_logits = out["logits"][:, :-1, :].float()
        shift_lbl = lbl[:, 1:]
        shift_suf = suffix_mask[:, 1:]
        active = (shift_lbl != -100) & shift_suf
        safe_targets = shift_lbl.clamp(min=0)
        lp = F.log_softmax(shift_logits, dim=-1)
        tok_lp = lp.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        active_f = active.float()
        return (tok_lp * active_f).sum(dim=1) / active_f.sum(dim=1).clamp_min(1.0)

    # Focus on divergent tail tokens (from first token where win != lose onward)
    diff = (win_ids != lose_ids) | (win_labels != lose_labels)
    suffix_mask = torch.cumsum(diff.long(), dim=1) > 0
    win_lp = _avg_suffix_logp(win_ids, win_mask, win_labels, suffix_mask)
    lose_lp = _avg_suffix_logp(lose_ids, lose_mask, lose_labels, suffix_mask)
    return F.softplus(-beta * (win_lp - lose_lp)).mean()


def load_jsonl(path: Path, limit: Optional[int] = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_seed_fens(anchor_rows: list[dict[str, Any]], max_fens: int = 3000) -> list[tuple[str, str]]:
    seeds: list[tuple[str, str]] = []
    for row in anchor_rows:
        fen = _extract_fen_from_prompt(row.get("prompt", ""))
        if not fen:
            continue
        eco = ""
        for line in row.get("prompt", "").splitlines():
            if line.startswith("ECO: "):
                eco = line[5:].strip()
                break
        seeds.append((fen, eco))
        if len(seeds) >= max_fens:
            break
    return seeds


@torch.no_grad()
def _student_pick_move(
    model: MiniMindPRH,
    tok,
    board: chess.Board,
    device: torch.device,
    eco: str = "",
    temperature: float = 0.35,
    max_new_tokens: int = 96,
) -> tuple[chess.Move, bool]:
    """Sample/generate a move from the student; only falls back to legal scoring if illegal."""
    prompt_body = format_chess_prompt(board, eco=eco, include_legal=True, include_pieces=True)
    full_prompt = f"<|bos|><|system|>{CHESS_SYSTEM_PROMPT}<|user|>{prompt_body}<|assistant|>"
    prompt_ids = tok(full_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=0.9,
        repetition_penalty=1.05,
    )
    raw = tok.decode(out_ids[0, prompt_ids.shape[1] :], skip_special_tokens=True).strip()
    _, gen_uci = extract_think_and_move(raw)
    legal_set = {m.uci() for m in board.legal_moves}
    if gen_uci in legal_set:
        return chess.Move.from_uci(gen_uci), True

    _, _, ranked = predict_chess_move(
        model, tok, board, device, eco=eco, include_legal=True, max_new_tokens=max_new_tokens
    )
    chosen_uci = ranked[0][0] if ranked else next(iter(legal_set))
    return chess.Move.from_uci(chosen_uci), False


def harvest_and_grade_round(
    model: MiniMindPRH,
    tok,
    device: torch.device,
    teacher: Any,
    seed_fens: list[tuple[str, str]],
    games_per_round: int,
    max_plies: int,
    positions_cap: int,
    teacher_depth: int,
    teacher_multipv: int,
    sparring_skill: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    model.eval()
    collected: list[tuple[chess.Board, str, chess.Move]] = []
    gen_legal_ok = 0
    gen_total = 0

    for g_idx in range(games_per_round):
        if len(collected) >= positions_cap:
            break
        use_seed = bool(seed_fens) and (g_idx % 2 == 1)
        if use_seed:
            fen, eco = rng.choice(seed_fens)
            board = chess.Board(fen)
        else:
            board = chess.Board()
            eco = ""

        # Alternate pure self-play vs sparring against Stockfish (white or black)
        sparring_side: Optional[chess.Color] = None
        if g_idx % 2 == 1:
            sparring_side = chess.BLACK if (g_idx // 2) % 2 == 0 else chess.WHITE

        for _ in range(max_plies):
            if board.is_game_over() or len(collected) >= positions_cap:
                break
            if sparring_side is not None and board.turn == sparring_side:
                mv = teacher.choose_sparring_move(board, depth=4, skill_level=sparring_skill)
                board.push(mv)
                continue

            mv, was_legal = _student_pick_move(model, tok, board, device, eco=eco)
            gen_total += 1
            if was_legal:
                gen_legal_ok += 1
            collected.append((board.copy(stack=False), eco, mv))
            board.push(mv)

    sft_records: list[dict[str, Any]] = []
    pref_records: list[dict[str, Any]] = []
    cp_losses: list[int] = []
    best_matches = 0
    blunders = 0
    mistakes = 0

    for board, eco, stu_move in collected:
        eval_info = teacher.evaluate_move(
            board, stu_move, depth=teacher_depth, multipv=teacher_multipv
        )
        cp_loss = int(eval_info["cp_loss"])
        cp_losses.append(cp_loss)
        if stu_move == eval_info["best_move"] or cp_loss <= 10:
            best_matches += 1
        if cp_loss >= 80:
            mistakes += 1
        if cp_loss >= 200:
            blunders += 1

        sft_rec, pref_rec = build_teacher_rl_sample(board, eco, stu_move, eval_info, rng)
        sft_records.append(sft_rec)
        if pref_rec is not None:
            pref_records.append(pref_rec)

    n_pos = max(len(cp_losses), 1)
    stats = {
        "positions": float(len(cp_losses)),
        "acpl": sum(cp_losses) / n_pos,
        "best_rate": best_matches / n_pos,
        "mistake_rate": mistakes / n_pos,
        "blunder_rate": blunders / n_pos,
        "gen_legal_rate": gen_legal_ok / max(gen_total, 1),
    }
    return sft_records, pref_records, stats


def train_rl_round(
    model: MiniMindPRH,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    tok,
    device: torch.device,
    dtype: torch.dtype,
    backend: str,
    sft_samples: list[dict[str, Any]],
    pref_samples: list[dict[str, Any]],
    pairs_loader: Optional[DataLoader],
    pairs_iter: Any,
    max_len: int,
    batch_size: int,
    grad_accum: int,
    pref_weight: float,
    pref_every: int,
    prh_every: int,
    inv_weight: float,
    sigreg_weight: float,
    xm: Any = None,
) -> tuple[dict[str, float], Any]:
    if len(sft_samples) < batch_size:
        return {"loss": 0.0, "pref_loss": 0.0, "steps": 0.0}, pairs_iter

    model.train()
    num_workers = 0 if backend in ("tpu", "xla") else 2
    ds = WeightedSFTDataset(sft_samples, tok, max_len=max_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers)

    pref_iter = None
    pref_loader = None
    pref_bsz = max(2, batch_size // 2)
    if len(pref_samples) >= pref_bsz and pref_weight > 0.0:
        pref_ds = PreferencePairDataset(pref_samples, tok, max_len=max_len)
        pref_loader = DataLoader(pref_ds, batch_size=pref_bsz, shuffle=True, drop_last=True, num_workers=num_workers)
        pref_iter = iter(pref_loader)

    total_loss = 0.0
    total_pref = 0.0
    opt_steps = 0
    pref_count = 0
    accum = 0
    optimizer.zero_grad(set_to_none=True)

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        weights = batch["weight"].to(device)

        if backend == "cuda":
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(input_ids, attention_mask=attention_mask)
                loss = weighted_sft_loss(out["logits"], labels, weights)
            scaler.scale(loss / grad_accum).backward()
        else:
            out = model(input_ids, attention_mask=attention_mask)
            loss = weighted_sft_loss(out["logits"], labels, weights)
            (loss / grad_accum).backward()
            if backend == "tpu":
                torch.accelerator.synchronize()

        total_loss += float(loss.detach().cpu().item())
        accum += 1
        if accum < grad_accum:
            continue

        # Contrastive blunder-avoidance step
        if pref_iter is not None and pref_every > 0 and (opt_steps + 1) % pref_every == 0:
            try:
                pb = next(pref_iter)
            except StopIteration:
                pref_iter = iter(pref_loader)
                pb = next(pref_iter)
            if backend == "cuda":
                with torch.amp.autocast("cuda", dtype=dtype):
                    p_loss = pref_weight * preference_margin_loss(
                        model,
                        pb["win_ids"].to(device),
                        pb["win_mask"].to(device),
                        pb["win_labels"].to(device),
                        pb["lose_ids"].to(device),
                        pb["lose_mask"].to(device),
                        pb["lose_labels"].to(device),
                    )
                scaler.scale(p_loss).backward()
            else:
                p_loss = pref_weight * preference_margin_loss(
                    model,
                    pb["win_ids"].to(device),
                    pb["win_mask"].to(device),
                    pb["win_labels"].to(device),
                    pb["lose_ids"].to(device),
                    pb["lose_mask"].to(device),
                    pb["lose_labels"].to(device),
                )
                p_loss.backward()
                if backend == "tpu":
                    torch.accelerator.synchronize()
            total_pref += float(p_loss.detach().cpu().item())
            pref_count += 1

        # PRH Good-View retention step
        if pairs_iter is not None and prh_every > 0 and (opt_steps + 1) % prh_every == 0:
            try:
                p_batch = next(pairs_iter)
            except StopIteration:
                pairs_iter = iter(pairs_loader)
                p_batch = next(pairs_iter)
            v1_ids = p_batch["view1_ids"].to(device)
            v1_mask = p_batch["view1_mask"].to(device)
            v2_ids = p_batch["view2_ids"].to(device)
            v2_mask = p_batch["view2_mask"].to(device)
            if backend == "cuda":
                with torch.amp.autocast("cuda", dtype=dtype):
                    prh_out = model.forward_good_views(
                        v1_ids, v1_mask, v2_ids, v2_mask,
                        ntp_weight=0.25, inv_weight=inv_weight, sigreg_weight=sigreg_weight,
                    )
                scaler.scale(prh_out["loss"]).backward()
            else:
                prh_out = model.forward_good_views(
                    v1_ids, v1_mask, v2_ids, v2_mask,
                    ntp_weight=0.25, inv_weight=inv_weight, sigreg_weight=sigreg_weight,
                )
                prh_out["loss"].backward()
                if backend == "tpu":
                    torch.accelerator.synchronize()

        if backend == "cuda":
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        elif backend == "xla" and xm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            xm.optimizer_step(optimizer)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if backend == "tpu":
                torch.accelerator.synchronize()

        optimizer.zero_grad(set_to_none=True)
        accum = 0
        opt_steps += 1

    n_batches = max(len(loader), 1)
    return {
        "loss": total_loss / n_batches,
        "pref_loss": total_pref / max(pref_count, 1),
        "steps": float(opt_steps),
    }, pairs_iter


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous Chess RL + Stockfish Teacher for MiniMind-PRH")
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--init_from", type=str, required=True, help="Starting checkpoint (e.g. chess_tribui27_64m_v2/latest.pt)")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--anchor_jsonl", type=str, default=None, help="Original Tribui27 chess_train.jsonl to preserve human style")
    parser.add_argument("--pairs_jsonl", type=str, default=None, help="chess_good_views.jsonl for PRH alignment retention")
    parser.add_argument("--stockfish", type=str, default=None, help="Path to Stockfish executable")
    parser.add_argument("--rounds", type=int, default=0, help="0 = run continuously until stopped or compute runs out")
    parser.add_argument("--games_per_round", type=int, default=4)
    parser.add_argument("--max_plies", type=int, default=40)
    parser.add_argument("--positions_per_round", type=int, default=72)
    parser.add_argument("--teacher_depth", type=int, default=10)
    parser.add_argument("--teacher_multipv", type=int, default=3)
    parser.add_argument("--sparring_skill", type=int, default=4)
    parser.add_argument("--replay_size", type=int, default=6000)
    parser.add_argument("--train_samples_per_round", type=int, default=256)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--pref_weight", type=float, default=0.30)
    parser.add_argument("--pref_every", type=int, default=3)
    parser.add_argument("--prh_every", type=int, default=6)
    parser.add_argument("--inv_weight", type=float, default=1.5)
    parser.add_argument("--sigreg_weight", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    device, dtype, hw_name, backend = detect_device_and_dtype()
    print(f"[chess-rl] Hardware: {hw_name} | device={device} | dtype={dtype} | backend={backend}")

    xm = None
    if backend == "xla":
        import torch_xla.core.xla_model as xm  # type: ignore

    sf_path = find_stockfish(args.stockfish)
    print(f"[chess-rl] Stockfish Teacher: {sf_path} (depth={args.teacher_depth}, multipv={args.teacher_multipv})")

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = out_dir / "latest.pt"
    rl_state_path = out_dir / "rl_state.json"
    replay_path = out_dir / "rl_replay.jsonl"
    pref_replay_path = out_dir / "rl_pref_replay.jsonl"
    metrics_path = out_dir / "rl_metrics.jsonl"

    load_path = latest_ckpt if (args.resume and latest_ckpt.exists()) else Path(args.init_from)
    ckpt = torch.load(load_path, map_location="cpu", weights_only=False)
    config = PRHMiniMindConfig(**ckpt["config"])
    config.save_json(out_dir / "config.json")

    model = MiniMindPRH(config)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    if backend in ("tpu", "xla"):
        model = model.to(device)
    else:
        model = model.to(device=device, dtype=dtype)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    if args.resume and latest_ckpt.exists() and ckpt.get("optimizer"):
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception:
            pass

    use_cuda_scaler = backend == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_scaler)

    rl_state = {"round": 0, "global_step": int(ckpt.get("step", 0)), "best_acpl": 1e9}
    if args.resume and rl_state_path.exists():
        try:
            rl_state.update(json.loads(rl_state_path.read_text(encoding="utf-8")))
        except Exception:
            pass

    anchor_rows = load_jsonl(Path(args.anchor_jsonl), limit=8000) if args.anchor_jsonl else []
    seed_fens = load_seed_fens(anchor_rows)
    replay_sft = load_jsonl(replay_path) if args.resume else []
    replay_pref = (
        [r for r in load_jsonl(pref_replay_path) if "Đánh giá các nước hợp lệ." in r.get("win_response", "")]
        if args.resume
        else []
    )
    print(
        f"[chess-rl] Loaded ckpt={load_path} | start_round={rl_state['round']} | "
        f"replay={len(replay_sft)} | pref_replay={len(replay_pref)} | anchor={len(anchor_rows)}"
    )

    num_workers = 0 if backend in ("tpu", "xla") else 2
    pairs_loader = None
    pairs_iter = None
    if args.pairs_jsonl and Path(args.pairs_jsonl).exists():
        pairs_ds = GoodViewPairDataset(args.pairs_jsonl, tok, max_len=min(args.max_len, 256))
        if len(pairs_ds) >= args.batch_size:
            pairs_loader = DataLoader(
                pairs_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=num_workers
            )
            pairs_iter = iter(pairs_loader)

    teacher = StockfishTeacher(sf_path, threads=2, hash_mb=64)
    start_time = time.time()
    start_round = int(rl_state["round"])
    target_round = (start_round + args.rounds) if args.rounds > 0 else None

    try:
        while target_round is None or int(rl_state["round"]) < target_round:
            r_t0 = time.time()
            cur_round = int(rl_state["round"]) + 1

            new_sft, new_pref, h_stats = harvest_and_grade_round(
                model=model,
                tok=tok,
                device=device,
                teacher=teacher,
                seed_fens=seed_fens,
                games_per_round=args.games_per_round,
                max_plies=args.max_plies,
                positions_cap=args.positions_per_round,
                teacher_depth=args.teacher_depth,
                teacher_multipv=args.teacher_multipv,
                sparring_skill=args.sparring_skill,
                rng=rng,
            )

            # Build mixed round training batch: new RL + old replay + human Tribui27 anchor
            hist_quota = min(len(replay_sft), max(args.train_samples_per_round // 3, 32))
            anchor_quota = min(len(anchor_rows), max(args.train_samples_per_round // 4, 24))
            hist_pick = rng.sample(replay_sft, hist_quota) if hist_quota > 0 else []
            anchor_pick = rng.sample(anchor_rows, anchor_quota) if anchor_quota > 0 else []
            round_train_sft = new_sft + hist_pick + anchor_pick
            rng.shuffle(round_train_sft)

            pref_hist_quota = min(len(replay_pref), max(len(new_pref), 16))
            round_pref = new_pref + (rng.sample(replay_pref, pref_hist_quota) if pref_hist_quota > 0 else [])
            rng.shuffle(round_pref)

            t_stats, pairs_iter = train_rl_round(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                tok=tok,
                device=device,
                dtype=dtype,
                backend=backend,
                sft_samples=round_train_sft,
                pref_samples=round_pref,
                pairs_loader=pairs_loader,
                pairs_iter=pairs_iter,
                max_len=args.max_len,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                pref_weight=args.pref_weight,
                pref_every=args.pref_every,
                prh_every=args.prh_every,
                inv_weight=args.inv_weight,
                sigreg_weight=args.sigreg_weight,
                xm=xm,
            )

            replay_sft = (replay_sft + new_sft)[-args.replay_size :]
            replay_pref = (replay_pref + new_pref)[-args.replay_size :]
            save_jsonl(replay_path, replay_sft)
            save_jsonl(pref_replay_path, replay_pref)

            rl_state["round"] = cur_round
            rl_state["global_step"] = int(rl_state["global_step"]) + int(t_stats["steps"])
            save_checkpoint(latest_ckpt, model, optimizer, rl_state["global_step"], config, backend=backend)

            if h_stats["positions"] >= 16 and h_stats["acpl"] < float(rl_state["best_acpl"]):
                rl_state["best_acpl"] = round(float(h_stats["acpl"]), 2)
                save_checkpoint(out_dir / "best_rl.pt", model, optimizer, rl_state["global_step"], config, backend=backend)

            rl_state_path.write_text(json.dumps(rl_state, indent=2), encoding="utf-8")

            row_log = {
                "round": cur_round,
                "global_step": rl_state["global_step"],
                "elapsed_sec": round(time.time() - start_time, 1),
                "round_sec": round(time.time() - r_t0, 1),
                **h_stats,
                **t_stats,
                "best_acpl": rl_state["best_acpl"],
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")

            print(
                f"[chess-rl] round={cur_round} | pos={int(h_stats['positions'])} | "
                f"ACPL={h_stats['acpl']:.1f}cp (best={rl_state['best_acpl']:.1f}) | "
                f"Best={h_stats['best_rate']*100:.1f}% | Blunder={h_stats['blunder_rate']*100:.1f}% | "
                f"LegalGen={h_stats['gen_legal_rate']*100:.1f}% | "
                f"loss={t_stats['loss']:.4f} pref={t_stats['pref_loss']:.4f} | "
                f"{row_log['round_sec']:.1f}s (total {row_log['elapsed_sec']/3600:.2f}h)",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\n[chess-rl] Stopped by user; latest checkpoint already saved.")
    finally:
        teacher.close()


if __name__ == "__main__":
    main()
