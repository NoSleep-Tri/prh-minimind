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
import queue
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from eval.eval_chess import _extract_fen_from_prompt, extract_think_and_move, score_legal_moves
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


class StockfishTeacherPool:
    """Thread-safe pool of StockfishTeacher workers for parallel grading."""

    def __init__(self, binary_path: str, workers: int = 2, threads_per_worker: int = 1, hash_mb: int = 48):
        self.workers = max(1, int(workers))
        self._pool: queue.Queue[StockfishTeacher] = queue.Queue()
        self._all: list[StockfishTeacher] = []
        for _ in range(self.workers):
            eng = StockfishTeacher(binary_path, threads=threads_per_worker, hash_mb=hash_mb)
            self._all.append(eng)
            self._pool.put(eng)

    def evaluate_move(
        self,
        board: chess.Board,
        student_move: chess.Move,
        depth: int = 10,
        multipv: int = 3,
    ) -> dict[str, Any]:
        eng = self._pool.get()
        try:
            return eng.evaluate_move(board, student_move, depth=depth, multipv=multipv)
        finally:
            self._pool.put(eng)

    def evaluate_batch(
        self,
        items: list[tuple[chess.Board, chess.Move]],
        depth: int = 10,
        multipv: int = 3,
    ) -> list[dict[str, Any]]:
        if not items:
            return []
        if self.workers == 1:
            return [self.evaluate_move(b, m, depth=depth, multipv=multipv) for b, m in items]
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futs = [ex.submit(self.evaluate_move, b, m, depth, multipv) for b, m in items]
            return [f.result() for f in futs]

    def choose_sparring_move(
        self,
        board: chess.Board,
        depth: int = 4,
        skill_level: int = 4,
    ) -> chess.Move:
        eng = self._pool.get()
        try:
            return eng.choose_sparring_move(board, depth=depth, skill_level=skill_level)
        finally:
            self._pool.put(eng)

    def close(self) -> None:
        for eng in self._all:
            eng.close()


def _fmt_cand(board: chess.Board, move: chess.Move) -> str:
    return f"{board.san(move)} ({move.uci()})"


def build_teacher_rl_sample(
    board: chess.Board,
    eco: str,
    student_move: chess.Move,
    eval_info: dict[str, Any],
    rng: random.Random,
    round_id: int = 0,
    raw_illegal: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Synthesize (sft_record, list_of_preference_pairs) from Stockfish grading.

    Generates:
    - Hard-negative preference pairs for inaccuracies (40-150 cp) and mistakes/blunders (>150 cp)
      with continuous delta_cp weighting clipped to [0.2, 2.0].
    - Direct illegal-move penalty preference pairs (weight 2.0) when student generated illegal output.
    """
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

    pref_pairs: list[dict[str, Any]] = []
    pref_w = round(min(2.0, max(0.2, cp_loss / 150.0)), 3)

    if cp_loss <= 25:
        response = build_adaptive_think_response(board, student_move, use_think=True)
        weight = 1.15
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
        if cp_loss >= 40 and chosen_move != student_move:
            pref_pairs.append(
                {
                    "prompt": prompt,
                    "system": CHESS_SYSTEM_PROMPT,
                    "win_response": f"<think>{neutral_think}</think>\n{chosen_move.uci()}",
                    "lose_response": f"<think>{neutral_think}</think>\n{student_move.uci()}",
                    "cp_loss": cp_loss,
                    "pref_weight": pref_w,
                    "is_illegal": False,
                    "round": round_id,
                }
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
        if best_move != student_move:
            pref_pairs.append(
                {
                    "prompt": prompt,
                    "system": CHESS_SYSTEM_PROMPT,
                    "win_response": f"<think>{neutral_think}</think>\n{best_move.uci()}",
                    "lose_response": f"<think>{neutral_think}</think>\n{student_move.uci()}",
                    "cp_loss": cp_loss,
                    "pref_weight": pref_w,
                    "is_illegal": False,
                    "round": round_id,
                }
            )

    if raw_illegal and raw_illegal != best_move.uci():
        pref_pairs.append(
            {
                "prompt": prompt,
                "system": CHESS_SYSTEM_PROMPT,
                "win_response": f"<think>{neutral_think}</think>\n{best_move.uci()}",
                "lose_response": f"<think>{neutral_think}</think>\n{raw_illegal}",
                "cp_loss": max(cp_loss, 300),
                "pref_weight": 2.0,
                "is_illegal": True,
                "round": round_id,
            }
        )
        weight = max(weight, 1.75)

    sft_rec = {
        "prompt": prompt,
        "response": response,
        "system": CHESS_SYSTEM_PROMPT,
        "weight": round(float(weight), 3),
        "cp_loss": cp_loss,
        "is_illegal": bool(raw_illegal),
        "round": round_id,
    }
    return sft_rec, pref_pairs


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
            "pref_weight": torch.tensor(float(row.get("pref_weight", 1.0)), dtype=torch.float32),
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
    pair_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Length-normalized contrastive SimPO margin weighted by delta_cp / illegal penalty."""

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
    per_pair = F.softplus(-beta * (win_lp - lose_lp))
    if pair_weights is not None:
        w = pair_weights.float().to(per_pair.device).clamp(min=0.2, max=2.0)
        return (per_pair * w).sum() / w.sum().clamp_min(1.0)
    return per_pair.mean()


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


def load_val_boards(val_jsonl: Optional[str | Path], max_samples: int = 100) -> list[tuple[chess.Board, str]]:
    if not val_jsonl or not Path(val_jsonl).exists():
        return []
    rows = load_jsonl(Path(val_jsonl), limit=max_samples)
    boards: list[tuple[chess.Board, str]] = []
    for row in rows:
        fen = _extract_fen_from_prompt(row.get("prompt", ""))
        if not fen:
            continue
        eco = ""
        for line in row.get("prompt", "").splitlines():
            if line.startswith("ECO: "):
                eco = line[5:].strip()
                break
        try:
            boards.append((chess.Board(fen), eco))
        except ValueError:
            continue
    return boards


def trim_replay_by_rounds(
    rows: list[dict[str, Any]],
    cur_round: int,
    keep_rounds: int = 5,
    max_items: int = 2000,
) -> list[dict[str, Any]]:
    """Keep only items from the most recent `keep_rounds` rounds (bounded by max_items)."""
    min_round = max(1, cur_round - max(1, keep_rounds) + 1)
    kept = [r for r in rows if int(r.get("round", cur_round)) >= min_round]
    return kept[-max_items:]


def sample_prioritized_replay(
    replay_rows: list[dict[str, Any]],
    quota: int,
    rng: random.Random,
    priority_ratio: float = 0.70,
) -> list[dict[str, Any]]:
    """Sample replay items prioritizing blunders/mistakes/illegal moves (70% by default)."""
    if quota <= 0 or not replay_rows:
        return []
    if len(replay_rows) <= quota:
        return list(replay_rows)

    prio = [r for r in replay_rows if int(r.get("cp_loss", 0)) >= 80 or bool(r.get("is_illegal", False))]
    norm = [r for r in replay_rows if not (int(r.get("cp_loss", 0)) >= 80 or bool(r.get("is_illegal", False)))]

    n_prio = min(len(prio), int(round(quota * priority_ratio)))
    n_norm = min(len(norm), quota - n_prio)
    picked = (rng.sample(prio, n_prio) if n_prio > 0 else []) + (rng.sample(norm, n_norm) if n_norm > 0 else [])

    if len(picked) < quota:
        rem = quota - len(picked)
        used = {id(x) for x in picked}
        leftover = [r for r in replay_rows if id(r) not in used]
        if leftover:
            picked.extend(rng.sample(leftover, min(rem, len(leftover))))
    return picked


@torch.no_grad()
def _student_pick_moves_batch(
    model: MiniMindPRH,
    tok,
    boards: list[chess.Board],
    ecos: list[str],
    device: torch.device,
    temperature: float = 0.32,
    max_new_tokens: int = 128,
    batch_size: int = 16,
) -> list[tuple[chess.Move, bool, str, str]]:
    """Batch-generate moves across multiple boards simultaneously (5-10x faster on TPU)."""
    if not boards:
        return []
    is_tpu = device.type in ("tpu", "xla")
    results: list[tuple[chess.Move, bool, str, str]] = []

    for start in range(0, len(boards), max(1, batch_size)):
        chunk_boards = boards[start : start + batch_size]
        chunk_ecos = ecos[start : start + batch_size]
        prompts: list[str] = []
        prompt_seqs: list[list[int]] = []
        for b, eco in zip(chunk_boards, chunk_ecos):
            body = format_chess_prompt(b, eco=eco, include_legal=True, include_pieces=True)
            full_p = f"<|bos|><|system|>{CHESS_SYSTEM_PROMPT}<|user|>{body}<|assistant|>"
            prompts.append(full_p)
            prompt_seqs.append(tok(full_p, add_special_tokens=False)["input_ids"])

        if device.type == "cpu" and len(chunk_boards) == 1:
            p_ids = torch.tensor([prompt_seqs[0]], dtype=torch.long, device=device)
            out_ids = model.generate(
                p_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_p=0.9, repetition_penalty=1.05
            )
            gen_seqs = [out_ids[0, p_ids.shape[1] :].tolist()]
        else:
            gen_seqs = model.generate_batch_static(
                prompt_seqs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                repetition_penalty=1.05,
                pad_batch_to=(batch_size if is_tpu else None),
                device=device,
            )

        for board, eco, full_p, g_ids in zip(chunk_boards, chunk_ecos, prompts, gen_seqs):
            raw = tok.decode(g_ids, skip_special_tokens=True).strip()
            think_text, gen_uci = extract_think_and_move(raw)
            legal_set = {m.uci() for m in board.legal_moves}
            if gen_uci in legal_set:
                results.append((chess.Move.from_uci(gen_uci), True, think_text, ""))
                continue

            after = raw.split("</think>")[-1].strip() if "</think>" in raw else raw
            raw_illegal = (gen_uci or (after.split()[0] if after.split() else "invalid"))[:24]
            ranked = score_legal_moves(
                model,
                tok,
                board,
                device,
                think_text=think_text,
                eco=eco,
                include_legal=True,
                full_prompt=full_p,
            )
            chosen_uci = ranked[0][0] if ranked else next(iter(legal_set))
            results.append((chess.Move.from_uci(chosen_uci), False, think_text, raw_illegal))

    return results


@torch.no_grad()
def _student_pick_move(
    model: MiniMindPRH,
    tok,
    board: chess.Board,
    device: torch.device,
    eco: str = "",
    temperature: float = 0.32,
    max_new_tokens: int = 128,
) -> tuple[chess.Move, bool, str, str]:
    """Single-board wrapper around `_student_pick_moves_batch`."""
    return _student_pick_moves_batch(
        model,
        tok,
        [board],
        [eco],
        device,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        batch_size=1,
    )[0]


def _grade_collected(
    teacher: Any,
    items: list[tuple[chess.Board, chess.Move]],
    depth: int,
    multipv: int,
) -> list[dict[str, Any]]:
    if hasattr(teacher, "evaluate_batch"):
        return teacher.evaluate_batch(items, depth=depth, multipv=multipv)
    return [teacher.evaluate_move(b, m, depth=depth, multipv=multipv) for b, m in items]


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
    round_id: int = 1,
    harvest_temp: float = 0.32,
    gen_batch_size: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    model.eval()
    t_harv = time.time()
    collected: list[tuple[chess.Board, str, chess.Move, str]] = []
    gen_legal_ok = 0
    gen_total = 0

    # Diverse non-repeating seed selection per round across all active games
    seed_pool = list(seed_fens)
    rng.shuffle(seed_pool)

    games: list[dict[str, Any]] = []
    for g_idx in range(games_per_round):
        use_seed = bool(seed_pool) and (g_idx % 5 != 0)
        if use_seed:
            fen, eco = seed_pool[g_idx % len(seed_pool)]
            board = chess.Board(fen)
        else:
            board = chess.Board()
            eco = ""
            for _ in range(rng.choice((2, 4))):
                if board.is_game_over():
                    break
                board.push(rng.choice(list(board.legal_moves)))

        sparring_side: Optional[chess.Color] = None
        if g_idx % 2 == 1:
            sparring_side = chess.BLACK if (g_idx // 2) % 2 == 0 else chess.WHITE
        games.append({"board": board, "eco": eco, "sparring": sparring_side})

    for _ in range(max_plies):
        if len(collected) >= positions_cap:
            break

        # Advance any active game whose turn is Stockfish sparring
        for g in games:
            b = g["board"]
            if not b.is_game_over() and g["sparring"] is not None and b.turn == g["sparring"]:
                mv = teacher.choose_sparring_move(b, depth=4, skill_level=sparring_skill)
                b.push(mv)

        active = [g for g in games if not g["board"].is_game_over()]
        if not active:
            break

        rem = positions_cap - len(collected)
        if len(active) > rem:
            active = active[:rem]

        picks = _student_pick_moves_batch(
            model,
            tok,
            [g["board"] for g in active],
            [g["eco"] for g in active],
            device,
            temperature=harvest_temp,
            max_new_tokens=128,
            batch_size=gen_batch_size,
        )
        for g, (mv, was_legal, _, raw_illegal) in zip(active, picks):
            b = g["board"]
            gen_total += 1
            if was_legal:
                gen_legal_ok += 1
            collected.append((b.copy(stack=False), g["eco"], mv, raw_illegal))
            b.push(mv)

    harv_sec = time.time() - t_harv
    t_sf = time.time()
    evals = _grade_collected(
        teacher,
        [(b, m) for b, _, m, _ in collected],
        depth=teacher_depth,
        multipv=teacher_multipv,
    )
    sf_sec = time.time() - t_sf

    sft_records: list[dict[str, Any]] = []
    pref_records: list[dict[str, Any]] = []
    cp_losses: list[int] = []
    best_matches = 0
    blunders = 0
    mistakes = 0

    for (board, eco, stu_move, raw_illegal), eval_info in zip(collected, evals):
        cp_loss = int(eval_info["cp_loss"])
        cp_losses.append(cp_loss)
        if not raw_illegal and (stu_move == eval_info["best_move"] or cp_loss <= 10):
            best_matches += 1
        if cp_loss >= 80:
            mistakes += 1
        if cp_loss >= 200 or raw_illegal:
            blunders += 1

        sft_rec, new_prefs = build_teacher_rl_sample(
            board, eco, stu_move, eval_info, rng, round_id=round_id, raw_illegal=raw_illegal
        )
        sft_records.append(sft_rec)
        pref_records.extend(new_prefs)

    n_pos = max(len(cp_losses), 1)
    stats = {
        "positions": float(len(cp_losses)),
        "acpl": sum(cp_losses) / n_pos,
        "best_rate": best_matches / n_pos,
        "mistake_rate": mistakes / n_pos,
        "blunder_rate": blunders / n_pos,
        "gen_legal_rate": gen_legal_ok / max(gen_total, 1),
        "harvest_sec": round(harv_sec, 1),
        "sf_sec": round(sf_sec, 1),
    }
    return sft_records, pref_records, stats


@torch.no_grad()
def evaluate_fixed_val(
    model: MiniMindPRH,
    tok,
    device: torch.device,
    val_boards: list[tuple[chess.Board, str]],
    teacher: Any,
    depth: int = 10,
    gen_batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate greedy policy on a fixed set of validation positions using batched generation."""
    if not val_boards:
        return {}
    model.eval()
    picks = _student_pick_moves_batch(
        model,
        tok,
        [b for b, _ in val_boards],
        [eco for _, eco in val_boards],
        device,
        temperature=0.0,
        max_new_tokens=128,
        batch_size=gen_batch_size,
    )
    chosen: list[tuple[chess.Board, chess.Move]] = []
    legal_ok = 0
    for (board, _), (mv, was_legal, _, _) in zip(val_boards, picks):
        if was_legal:
            legal_ok += 1
        chosen.append((board, mv))

    evals = _grade_collected(teacher, chosen, depth=depth, multipv=1)
    cp_losses: list[int] = []
    best_cnt = 0
    blunder_cnt = 0
    for (_, stu_mv), ev in zip(chosen, evals):
        cp_loss = int(ev["cp_loss"])
        cp_losses.append(cp_loss)
        if stu_mv == ev["best_move"] or cp_loss <= 10:
            best_cnt += 1
        if cp_loss >= 200:
            blunder_cnt += 1

    n = max(len(cp_losses), 1)
    return {
        "val_positions": float(len(cp_losses)),
        "val_acpl": sum(cp_losses) / n,
        "val_best_rate": best_cnt / n,
        "val_blunder_rate": blunder_cnt / n,
        "val_legal_rate": legal_ok / n,
    }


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

        # Contrastive blunder/inaccuracy/illegal-avoidance step
        if pref_iter is not None and pref_every > 0 and (opt_steps + 1) % pref_every == 0:
            try:
                pb = next(pref_iter)
            except StopIteration:
                pref_iter = iter(pref_loader)
                pb = next(pref_iter)
            p_w = pb["pref_weight"].to(device)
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
                        pair_weights=p_w,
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
                    pair_weights=p_w,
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
    parser.add_argument("--endgame_jsonl", type=str, default=None, help="Optional GM endgame SFT JSONL for conversion training")
    parser.add_argument("--endgame_ratio", type=float, default=0.40, help="Fraction of endgame seeds/anchors when --endgame_jsonl is set")
    parser.add_argument("--val_jsonl", type=str, default=None, help="Fixed chess_val.jsonl for clean validation every N rounds")
    parser.add_argument("--pairs_jsonl", type=str, default=None, help="chess_good_views.jsonl for PRH alignment retention")
    parser.add_argument("--stockfish", type=str, default=None, help="Path to Stockfish executable")
    parser.add_argument("--rounds", type=int, default=0, help="0 = run continuously until stopped or compute runs out")
    parser.add_argument("--games_per_round", type=int, default=10)
    parser.add_argument("--max_plies", type=int, default=40)
    parser.add_argument("--positions_per_round", type=int, default=160)
    parser.add_argument("--harvest_temp", type=float, default=0.32, help="Sampling temperature during RL harvest (0.28-0.35)")
    parser.add_argument("--teacher_depth", type=int, default=10)
    parser.add_argument("--teacher_multipv", type=int, default=3)
    parser.add_argument("--teacher_workers", type=int, default=2, help="Parallel Stockfish worker processes")
    parser.add_argument("--gen_batch_size", type=int, default=16, help="So van co sinh nuoc di song song")
    parser.add_argument("--sparring_skill", type=int, default=4)
    parser.add_argument("--replay_rounds", type=int, default=5, help="Keep replay samples from last K rounds")
    parser.add_argument("--replay_size", type=int, default=2000)
    parser.add_argument("--train_samples_per_round", type=int, default=320)
    parser.add_argument("--anchor_ratio", type=float, default=0.20, help="Fraction of SFT anchor data per round")
    parser.add_argument("--val_samples", type=int, default=100)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--val_depth", type=int, default=10)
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
    print(
        f"[chess-rl] Stockfish Teacher: {sf_path} "
        f"(workers={args.teacher_workers}, base_depth={args.teacher_depth}, multipv={args.teacher_multipv})"
    )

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

    rl_state: dict[str, Any] = {
        "round": 0,
        "global_step": int(ckpt.get("step", 0)),
        "best_acpl": 1e9,
        "best_acpl_ma5": 1e9,
        "best_val_acpl": 1e9,
        "active_teacher_depth": int(args.teacher_depth),
        "acpl_history": [],
    }
    if args.resume and rl_state_path.exists():
        try:
            rl_state.update(json.loads(rl_state_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    if not rl_state.get("acpl_history") and metrics_path.exists():
        past_metrics = load_jsonl(metrics_path)
        rl_state["acpl_history"] = [float(m["acpl"]) for m in past_metrics[-5:] if "acpl" in m]

    start_round = int(rl_state["round"])
    anchor_rows = load_jsonl(Path(args.anchor_jsonl), limit=8000) if args.anchor_jsonl else []
    endgame_rows = load_jsonl(Path(args.endgame_jsonl), limit=8000) if args.endgame_jsonl else []
    seed_fens = load_seed_fens(anchor_rows)
    endgame_fens = load_seed_fens(endgame_rows)
    if endgame_fens and seed_fens:
        n_eg = max(1, int(round(len(seed_fens) * args.endgame_ratio / max(1.0 - args.endgame_ratio, 0.1))))
        eg_sample = [endgame_fens[i % len(endgame_fens)] for i in range(n_eg)]
        seed_fens = seed_fens + eg_sample
    elif endgame_fens:
        seed_fens = endgame_fens
    val_boards = load_val_boards(args.val_jsonl, max_samples=args.val_samples)

    replay_sft = load_jsonl(replay_path) if args.resume else []
    for r in replay_sft:
        r.setdefault("round", max(1, start_round))
    replay_sft = trim_replay_by_rounds(
        replay_sft, max(1, start_round), keep_rounds=args.replay_rounds, max_items=args.replay_size
    )

    replay_pref = (
        [r for r in load_jsonl(pref_replay_path) if "Đánh giá các nước hợp lệ." in r.get("win_response", "")]
        if args.resume
        else []
    )
    for r in replay_pref:
        r.setdefault("round", max(1, start_round))
    replay_pref = trim_replay_by_rounds(
        replay_pref, max(1, start_round), keep_rounds=args.replay_rounds, max_items=args.replay_size
    )

    print(
        f"[chess-rl] Loaded ckpt={load_path} | start_round={start_round} | "
        f"replay={len(replay_sft)} | pref_replay={len(replay_pref)} | "
        f"anchor={len(anchor_rows)} | endgame={len(endgame_rows)} | val_fixed={len(val_boards)}"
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

    teacher = StockfishTeacherPool(
        sf_path,
        workers=args.teacher_workers,
        threads_per_worker=1 if args.teacher_workers > 1 else 2,
        hash_mb=48,
    )
    start_time = time.time()
    target_round = (start_round + args.rounds) if args.rounds > 0 else None

    try:
        while target_round is None or int(rl_state["round"]) < target_round:
            r_t0 = time.time()
            cur_round = int(rl_state["round"]) + 1
            cur_depth = int(rl_state.get("active_teacher_depth", args.teacher_depth))

            new_sft, new_pref, h_stats = harvest_and_grade_round(
                model=model,
                tok=tok,
                device=device,
                teacher=teacher,
                seed_fens=seed_fens,
                games_per_round=args.games_per_round,
                max_plies=args.max_plies,
                positions_cap=args.positions_per_round,
                teacher_depth=cur_depth,
                teacher_multipv=args.teacher_multipv,
                sparring_skill=args.sparring_skill,
                rng=rng,
                round_id=cur_round,
                harvest_temp=args.harvest_temp,
                gen_batch_size=args.gen_batch_size,
            )

            # 5-round prioritized replay (70% blunder/mistake/illegal) + ~20% Tribui27/GM-Endgame SFT anchor
            hist_quota = min(len(replay_sft), max(args.train_samples_per_round // 2, 48))
            hist_pick = sample_prioritized_replay(replay_sft, hist_quota, rng, priority_ratio=0.70)
            rl_part = new_sft + hist_pick
            anchor_target = int(round(len(rl_part) * args.anchor_ratio / max(1.0 - args.anchor_ratio, 0.1)))
            total_anchor_pool = len(anchor_rows) + len(endgame_rows)
            anchor_quota = min(total_anchor_pool, max(anchor_target, 24)) if total_anchor_pool > 0 else 0
            if endgame_rows and anchor_rows:
                n_eg_anchor = min(len(endgame_rows), int(round(anchor_quota * args.endgame_ratio)))
                n_sty_anchor = min(len(anchor_rows), anchor_quota - n_eg_anchor)
                anchor_pick = (
                    (rng.sample(anchor_rows, n_sty_anchor) if n_sty_anchor > 0 else [])
                    + (rng.sample(endgame_rows, n_eg_anchor) if n_eg_anchor > 0 else [])
                )
            elif endgame_rows:
                anchor_pick = rng.sample(endgame_rows, min(len(endgame_rows), anchor_quota))
            elif anchor_rows:
                anchor_pick = rng.sample(anchor_rows, min(len(anchor_rows), anchor_quota))
            else:
                anchor_pick = []
            round_train_sft = rl_part + anchor_pick
            rng.shuffle(round_train_sft)

            pref_hist_quota = min(len(replay_pref), max(len(new_pref), 32))
            pref_pick = sample_prioritized_replay(replay_pref, pref_hist_quota, rng, priority_ratio=0.75)
            round_pref = new_pref + pref_pick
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

            replay_sft = trim_replay_by_rounds(
                replay_sft + new_sft, cur_round, keep_rounds=args.replay_rounds, max_items=args.replay_size
            )
            replay_pref = trim_replay_by_rounds(
                replay_pref + new_pref, cur_round, keep_rounds=args.replay_rounds, max_items=args.replay_size
            )
            save_jsonl(replay_path, replay_sft)
            save_jsonl(pref_replay_path, replay_pref)

            rl_state["round"] = cur_round
            rl_state["global_step"] = int(rl_state["global_step"]) + int(t_stats["steps"])
            acpl_hist = [float(x) for x in rl_state.get("acpl_history", [])]
            acpl_hist.append(round(float(h_stats["acpl"]), 2))
            rl_state["acpl_history"] = acpl_hist[-10:]
            acpl_ma5 = sum(acpl_hist[-5:]) / len(acpl_hist[-5:])
            if h_stats["acpl"] < float(rl_state["best_acpl"]):
                rl_state["best_acpl"] = round(float(h_stats["acpl"]), 2)

            save_checkpoint(latest_ckpt, model, optimizer, rl_state["global_step"], config, backend=backend)

            if h_stats["positions"] >= 16 and acpl_ma5 < float(rl_state["best_acpl_ma5"]):
                rl_state["best_acpl_ma5"] = round(float(acpl_ma5), 2)
                save_checkpoint(out_dir / "best_rl.pt", model, optimizer, rl_state["global_step"], config, backend=backend)

            val_stats: dict[str, float] = {}
            if val_boards and args.val_every > 0 and (cur_round % args.val_every == 0):
                val_stats = evaluate_fixed_val(
                    model=model,
                    tok=tok,
                    device=device,
                    val_boards=val_boards,
                    teacher=teacher,
                    depth=args.val_depth,
                    gen_batch_size=args.gen_batch_size,
                )
                if val_stats["val_acpl"] < float(rl_state["best_val_acpl"]):
                    rl_state["best_val_acpl"] = round(float(val_stats["val_acpl"]), 2)
                    save_checkpoint(
                        out_dir / "best_val.pt", model, optimizer, rl_state["global_step"], config, backend=backend
                    )
                if val_stats["val_acpl"] < 150.0 and int(rl_state.get("active_teacher_depth", args.teacher_depth)) < args.teacher_depth + 2:
                    rl_state["active_teacher_depth"] = args.teacher_depth + 2
                    print(
                        f"[chess-rl] val_ACPL={val_stats['val_acpl']:.1f} < 150cp -> "
                        f"upgraded teacher_depth to {rl_state['active_teacher_depth']}",
                        flush=True,
                    )

            rl_state_path.write_text(json.dumps(rl_state, indent=2), encoding="utf-8")

            row_log = {
                "round": cur_round,
                "global_step": rl_state["global_step"],
                "elapsed_sec": round(time.time() - start_time, 1),
                "round_sec": round(time.time() - r_t0, 1),
                "teacher_depth": cur_depth,
                "acpl_ma5": round(acpl_ma5, 2),
                "best_acpl_ma5": rl_state["best_acpl_ma5"],
                **h_stats,
                **t_stats,
                **val_stats,
                "best_acpl": rl_state["best_acpl"],
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(row_log) + "\n")

            print(
                f"[chess-rl] round={cur_round} | pos={int(h_stats['positions'])} | "
                f"ACPL={h_stats['acpl']:.1f}cp ma5={acpl_ma5:.1f}cp (best_ma5={rl_state['best_acpl_ma5']:.1f}) | "
                f"Best={h_stats['best_rate']*100:.1f}% | Blunder={h_stats['blunder_rate']*100:.1f}% | "
                f"LegalGen={h_stats['gen_legal_rate']*100:.1f}% | "
                f"loss={t_stats['loss']:.4f} pref={t_stats['pref_loss']:.4f} | "
                f"{row_log['round_sec']:.1f}s (total {row_log['elapsed_sec']/3600:.2f}h)",
                flush=True,
            )
            if val_stats:
                print(
                    f"[chess-rl] VAL ({int(val_stats['val_positions'])} fixed pos) @ round={cur_round} | "
                    f"val_ACPL={val_stats['val_acpl']:.1f}cp (best_val={rl_state['best_val_acpl']:.1f}) | "
                    f"val_Best={val_stats['val_best_rate']*100:.1f}% | "
                    f"val_Blunder={val_stats['val_blunder_rate']*100:.1f}% | "
                    f"val_LegalGen={val_stats['val_legal_rate']*100:.1f}%",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n[chess-rl] Stopped by user; latest checkpoint already saved.")
    finally:
        teacher.close()


if __name__ == "__main__":
    main()
