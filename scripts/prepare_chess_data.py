"""Prepare Tribui27-style Chess SFT (with adaptive <think>) & PRH Good-View datasets.

Uses all games (wins, draws, and losses by default) to capture authentic human
playstyle, and leverages real PGN clock times + board complexity (legal moves,
captures, checks, check state) to synthesize adaptive ``<think>...</think>``
reasoning traces (fast / medium / deep) before emitting ``move_uci``.
"""

import argparse
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Optional

import chess
import chess.pgn

CHESS_SYSTEM_PROMPT = (
    "Bạn là AI cờ vua học theo phong cách con người của Tribui27. "
    "Tự đánh giá độ phức tạp thế cờ để suy nghĩ ngắn hoặc sâu trong thẻ <think>...</think>, "
    "rồi trả về đúng 1 nước đi hợp lệ (UCI)."
)


def format_board_pieces(board: chess.Board) -> str:
    """List explicit piece coordinates W[...] B[...] so small LMs don't need to unpack FEN digits."""
    order = [chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN]
    sym_map = {chess.KING: "K", chess.QUEEN: "Q", chess.ROOK: "R", chess.BISHOP: "B", chess.KNIGHT: "N", chess.PAWN: ""}
    sides = []
    for color, tag in ((chess.WHITE, "W"), (chess.BLACK, "B")):
        items = []
        for pt in order:
            pref = sym_map[pt]
            for sq in sorted(board.pieces(pt, color)):
                items.append(f"{pref}{chess.square_name(sq)}")
        sides.append(f"{tag}[{' '.join(items)}]")
    return " ".join(sides)


def format_chess_prompt(
    board: chess.Board,
    eco: str = "",
    include_legal: bool = True,
    include_pieces: bool = True,
) -> str:
    turn_str = "white" if board.turn == chess.WHITE else "black"
    parts = [f"FEN: {board.fen()}", f"Turn: {turn_str}"]
    if eco:
        parts.append(f"ECO: {eco}")
    if include_pieces:
        parts.append(f"Pieces: {format_board_pieces(board)}")
    if include_legal:
        legal = sorted(m.uci() for m in board.legal_moves)
        parts.append(f"Legal: {' '.join(legal)}")
    return "\n".join(parts)


def format_good_view_text(board: chess.Board, eco: str = "") -> str:
    turn_str = "white" if board.turn == chess.WHITE else "black"
    return f"FEN: {board.fen()} | Turn: {turn_str} | ECO: {eco or 'UNK'}"


def classify_think_budget(
    board: chess.Board,
    move: chess.Move,
    think_sec: Optional[float] = None,
) -> str:
    """Decide adaptive thinking depth ('fast' | 'medium' | 'deep') from board complexity & human clock."""
    n_legal = board.legal_moves.count()
    in_check = board.is_check()
    ply = board.ply()

    n_caps = 0
    n_chks = 0
    for m in board.legal_moves:
        if board.is_capture(m):
            n_caps += 1
        if board.gives_check(m):
            n_chks += 1

    # Single forced move -> always fast
    if n_legal <= 1:
        return "fast"

    # High tactical tension or long human think time -> deep (even in early openings)
    if in_check or (think_sec is not None and think_sec >= 12.0):
        return "deep"

    # Opening / low-branching / instant human move -> fast
    if n_legal <= 8 or ply <= 4:
        return "fast"
    if think_sec is not None and think_sec <= 3.0 and n_chks == 0 and n_caps <= 2:
        return "fast"

    if n_caps >= 4 and n_chks >= 2:
        return "deep"
    if (board.is_capture(move) or board.gives_check(move)) and n_legal >= 28:
        return "deep"

    return "medium"


def _fmt_cand(board: chess.Board, m: chess.Move) -> str:
    return f"{board.san(m)} ({m.uci()})"


def build_adaptive_think_response(
    board: chess.Board,
    move: chess.Move,
    think_sec: Optional[float] = None,
    use_think: bool = True,
) -> str:
    """Build either `<think>...</think>\\n<uci>` (adaptive fast/medium/deep) or bare `<uci>`."""
    uci = move.uci()
    if not use_think:
        return uci

    n_legal = board.legal_moves.count()
    in_check = board.is_check()
    ply = board.ply()

    cap_moves: list[chess.Move] = []
    chk_moves: list[chess.Move] = []
    other_move: Optional[chess.Move] = None
    for m in board.legal_moves:
        if board.is_capture(m):
            cap_moves.append(m)
        if board.gives_check(m):
            chk_moves.append(m)
        if other_move is None and m != move:
            other_move = m

    budget = classify_think_budget(board, move, think_sec=think_sec)
    chosen_str = _fmt_cand(board, move)

    if budget == "fast":
        note = "Khai cuộc quen" if ply <= 6 else "Thế cờ đơn giản"
        return f"<think>{note} ({n_legal} nước). Đi nhanh {chosen_str}.</think>\n{uci}"

    if budget == "medium":
        alt_move = next((m for m in cap_moves if m != move), None) or other_move
        cand_list = [chosen_str] + ([_fmt_cand(board, alt_move)] if alt_move else [])
        cand_str = ", ".join(dict.fromkeys(cand_list))
        return (
            f"<think>Cân nhắc {n_legal} nước ({len(cap_moves)} ăn quân, {len(chk_moves)} chiếu). "
            f"Xét {cand_str}; chọn {chosen_str} giữ thế chủ động.</think>\n{uci}"
        )

    # Deep tactical analysis (pair SAN with UCI so final move token matches exact square)
    tactical = [chosen_str] + [_fmt_cand(board, m) for m in chk_moves[:2]] + [_fmt_cand(board, m) for m in cap_moves[:2]]
    cand_str = ", ".join(list(dict.fromkeys(tactical))[:3])
    status = "Đang bị chiếu, phải xử lý an toàn Vua trước. " if in_check else ""
    reason = (
        "chiếu ép đối phương"
        if board.gives_check(move)
        else ("ăn quân đổi thế" if board.is_capture(move) else "củng cố trung tâm và an toàn Vua")
    )
    return (
        f"<think>Thế cờ phức tạp ({n_legal} nước, {len(cap_moves)} đòn ăn, {len(chk_moves)} nước chiếu). "
        f"{status}1) So sánh các ứng viên: {cand_str}. "
        f"2) Kiểm tra phản công của đối phương sau khi đi. "
        f"3) Chốt {chosen_str} để {reason}.</think>\n{uci}"
    )


def _read_pgn_text(input_path: Path) -> tuple[str, str]:
    """Return (pgn_text, jsonl_text) from a .zip, .pgn, or .jsonl path."""
    suffix = input_path.suffix.lower()
    if suffix == ".zip":
        pgn_parts, jsonl_parts = [], []
        with zipfile.ZipFile(input_path, "r") as zf:
            for name in zf.namelist():
                if name.lower().endswith(".pgn"):
                    pgn_parts.append(zf.read(name).decode("utf-8", errors="replace"))
                elif name.lower().endswith(".jsonl"):
                    jsonl_parts.append(zf.read(name).decode("utf-8", errors="replace"))
        return "\n\n".join(pgn_parts), "\n".join(jsonl_parts)
    if suffix == ".pgn":
        return input_path.read_text(encoding="utf-8", errors="replace"), ""
    if suffix == ".jsonl":
        return "", input_path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported input file type: {input_path}")


def _player_matches_filter(result: str, color: chess.Color, mode: str) -> bool:
    if mode == "all":
        return True
    if mode == "win":
        return (color == chess.WHITE and result == "1-0") or (color == chess.BLACK and result == "0-1")
    if mode == "win_draw":
        if result == "1/2-1/2":
            return True
        return (color == chess.WHITE and result == "1-0") or (color == chess.BLACK and result == "0-1")
    raise ValueError(f"Unknown result_filter: {mode}")


def prepare_chess_datasets(
    input_path: str | Path,
    out_dir: str | Path,
    player: str = "Tribui27",
    result_filter: str = "all",
    val_games_ratio: float = 0.08,
    include_legal: bool = True,
    use_think: bool = True,
    max_pairs: int = 16000,
    max_games: int = 0,
    seed: int = 42,
) -> dict[str, Path | int | dict[str, int]]:
    """Parse chess archive/PGN/JSONL into train/val SFT JSONL (with adaptive <think>) + PRH good_views."""
    in_path = Path(input_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pgn_text, jsonl_text = _read_pgn_text(in_path)
    rng = random.Random(seed)

    game_samples: list[list[dict[str, str]]] = []
    good_view_pairs: list[dict[str, str]] = []
    eco_views: dict[str, list[str]] = defaultdict(list)
    budget_counts = {"fast": 0, "medium": 0, "deep": 0}

    if pgn_text.strip():
        pgn_io = io.StringIO(pgn_text)
        target = player.strip().lower()
        while True:
            if max_games > 0 and len(game_samples) >= max_games:
                break
            game = chess.pgn.read_game(pgn_io)
            if game is None:
                break
            white = game.headers.get("White", "").strip().lower()
            black = game.headers.get("Black", "").strip().lower()
            result = game.headers.get("Result", "*").strip()
            eco = game.headers.get("ECO", "").strip()

            if target:
                if white == target:
                    player_color = chess.WHITE
                elif black == target:
                    player_color = chess.BLACK
                else:
                    continue
                if not _player_matches_filter(result, player_color, result_filter):
                    continue
            else:
                player_color = None

            moves_in_game: list[dict[str, str]] = []
            prev_clk: Optional[float] = None
            node = game
            while node.variations:
                nxt = node.variation(0)
                board = node.board()
                move = nxt.move
                cur_clk = nxt.clock()
                if player_color is not None:
                    is_target_turn = board.turn == player_color
                else:
                    is_target_turn = _player_matches_filter(result, board.turn, result_filter)

                think_sec: Optional[float] = None
                if is_target_turn and cur_clk is not None:
                    if prev_clk is not None:
                        think_sec = max(0.0, prev_clk - cur_clk)
                    prev_clk = cur_clk

                if is_target_turn:
                    budget = classify_think_budget(board, move, think_sec=think_sec)
                    budget_counts[budget] += 1
                    prompt = format_chess_prompt(board, eco=eco, include_legal=include_legal)
                    response = build_adaptive_think_response(
                        board, move, think_sec=think_sec, use_think=use_think
                    )
                    moves_in_game.append(
                        {
                            "system": CHESS_SYSTEM_PROMPT,
                            "prompt": prompt,
                            "response": response,
                        }
                    )
                    v1 = format_good_view_text(board, eco=eco)
                    v2 = format_good_view_text(board.mirror(), eco=eco)
                    good_view_pairs.append({"view1": v1, "view2": v2})
                    if eco:
                        eco_views[eco].append(v1)
                node = nxt

            if moves_in_game:
                game_samples.append(moves_in_game)
    elif jsonl_text.strip():
        flat: list[dict[str, str]] = []
        for line in jsonl_text.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fen = row.get("fen", "").strip()
            uci = row.get("move_uci", "").strip()
            res = row.get("result", "*")
            turn = row.get("turn", "")
            if not fen or not uci:
                continue
            board = chess.Board(fen)
            color = chess.WHITE if turn == "white" else chess.BLACK
            if not _player_matches_filter(res, color, result_filter):
                continue
            move = chess.Move.from_uci(uci)
            budget = classify_think_budget(board, move, think_sec=None)
            budget_counts[budget] += 1
            flat.append(
                {
                    "system": CHESS_SYSTEM_PROMPT,
                    "prompt": format_chess_prompt(board, include_legal=include_legal),
                    "response": build_adaptive_think_response(board, move, use_think=use_think),
                }
            )
            good_view_pairs.append(
                {
                    "view1": format_good_view_text(board),
                    "view2": format_good_view_text(board.mirror()),
                }
            )
        chunk = max(len(flat) // 20, 1)
        game_samples = [flat[i : i + chunk] for i in range(0, len(flat), chunk)]

    # Split by game so held-out validation positions come from unseen games
    rng.shuffle(game_samples)
    n_val_games = max(1, int(round(len(game_samples) * val_games_ratio))) if len(game_samples) > 1 else 0
    val_rows = [row for g in game_samples[:n_val_games] for row in g]
    train_rows = [row for g in game_samples[n_val_games:] for row in g]
    rng.shuffle(train_rows)

    for eco, views in eco_views.items():
        if len(views) < 2:
            continue
        rng.shuffle(views)
        for i in range(0, len(views) - 1, 2):
            good_view_pairs.append({"view1": views[i], "view2": views[i + 1]})

    rng.shuffle(good_view_pairs)
    if len(good_view_pairs) > max_pairs:
        good_view_pairs = good_view_pairs[:max_pairs]

    train_path = out_path / "chess_train.jsonl"
    val_path = out_path / "chess_val.jsonl"
    pairs_path = out_path / "chess_good_views.jsonl"

    for path, rows in [(train_path, train_rows), (val_path, val_rows), (pairs_path, good_view_pairs)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "train_path": train_path,
        "val_path": val_path,
        "pairs_path": pairs_path,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "good_view_pairs": len(good_view_pairs),
        "games_used": len(game_samples),
        "budgets": budget_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Tribui27 Chess SFT (Adaptive Think) + PRH datasets")
    parser.add_argument("--input", type=str, required=True, help="Path to .zip (no-sleep.zip), .pgn, or .jsonl")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--player", type=str, default="Tribui27", help="Player name in PGN (empty = both)")
    parser.add_argument("--result_filter", type=str, default="all", choices=["all", "win_draw", "win"])
    parser.add_argument("--val_games_ratio", type=float, default=0.08)
    parser.add_argument("--no_legal_hint", action="store_true", help="Omit Legal UCI move list from prompt")
    parser.add_argument("--no_think", action="store_true", help="Disable <think>...</think> reasoning traces")
    parser.add_argument("--max_pairs", type=int, default=16000)
    parser.add_argument("--max_games", type=int, default=0, help="0 = process all games")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = prepare_chess_datasets(
        input_path=args.input,
        out_dir=args.out_dir,
        player=args.player,
        result_filter=args.result_filter,
        val_games_ratio=args.val_games_ratio,
        include_legal=not args.no_legal_hint,
        use_think=not args.no_think,
        max_pairs=args.max_pairs,
        max_games=args.max_games,
        seed=args.seed,
    )
    print(
        f"[chess-prep] Games={stats['games_used']} | "
        f"Train={stats['train_samples']} | Val={stats['val_samples']} | "
        f"PRH pairs={stats['good_view_pairs']} | Budgets={stats['budgets']}"
    )


if __name__ == "__main__":
    main()
