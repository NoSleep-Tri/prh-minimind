"""Prepare Tribui27-style Chess SFT & PRH Good-View datasets from PGN / JSONL / ZIP.

Filters moves played by a target player (default ``Tribui27``) and optionally
only wins/draws, builds ``FEN -> move_uci`` SFT prompts (with legal move hints),
splits train/val by game to avoid leakage, and constructs PRH Good-View pairs
combining exact board mirror symmetry and same-ECO opening pairs.
"""

import argparse
import io
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import chess
import chess.pgn

CHESS_SYSTEM_PROMPT = (
    "Bạn là AI cờ vua học theo phong cách của Tribui27. "
    "Hãy chọn đúng 1 nước đi hợp lệ (UCI) tốt nhất cho thế cờ FEN."
)


def format_chess_prompt(board: chess.Board, eco: str = "", include_legal: bool = True) -> str:
    turn_str = "white" if board.turn == chess.WHITE else "black"
    parts = [f"FEN: {board.fen()}", f"Turn: {turn_str}"]
    if eco:
        parts.append(f"ECO: {eco}")
    if include_legal:
        legal = sorted(m.uci() for m in board.legal_moves)
        parts.append(f"Legal: {' '.join(legal)}")
    return "\n".join(parts)


def format_good_view_text(board: chess.Board, eco: str = "") -> str:
    turn_str = "white" if board.turn == chess.WHITE else "black"
    return f"FEN: {board.fen()} | Turn: {turn_str} | ECO: {eco or 'UNK'}"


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


def _player_won_or_drew(result: str, color: chess.Color, mode: str) -> bool:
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
    result_filter: str = "win_draw",
    val_games_ratio: float = 0.08,
    include_legal: bool = True,
    max_pairs: int = 12000,
    seed: int = 42,
) -> dict[str, Path | int]:
    """Parse chess archive/PGN/JSONL into train/val SFT JSONL + PRH good_views JSONL."""
    in_path = Path(input_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pgn_text, jsonl_text = _read_pgn_text(in_path)
    rng = random.Random(seed)

    game_samples: list[list[dict[str, str]]] = []
    good_view_pairs: list[dict[str, str]] = []
    eco_views: dict[str, list[str]] = defaultdict(list)

    if pgn_text.strip():
        pgn_io = io.StringIO(pgn_text)
        target = player.strip().lower()
        while True:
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
                if not _player_won_or_drew(result, player_color, result_filter):
                    continue
            else:
                player_color = None

            board = game.board()
            moves_in_game: list[dict[str, str]] = []
            for move in game.mainline_moves():
                if player_color is None or board.turn == player_color:
                    prompt = format_chess_prompt(board, eco=eco, include_legal=include_legal)
                    moves_in_game.append(
                        {
                            "system": CHESS_SYSTEM_PROMPT,
                            "prompt": prompt,
                            "response": move.uci(),
                        }
                    )
                    v1 = format_good_view_text(board, eco=eco)
                    mirrored = board.mirror()
                    v2 = format_good_view_text(mirrored, eco=eco)
                    good_view_pairs.append({"view1": v1, "view2": v2})
                    if eco:
                        eco_views[eco].append(v1)
                board.push(move)

            if moves_in_game:
                game_samples.append(moves_in_game)
    elif jsonl_text.strip():
        # Fallback if only raw JSONL (no PGN player headers) is provided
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
            if not _player_won_or_drew(res, color, result_filter):
                continue
            flat.append(
                {
                    "system": CHESS_SYSTEM_PROMPT,
                    "prompt": format_chess_prompt(board, include_legal=include_legal),
                    "response": uci,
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

    # Split by game so held-out validation positions are from unseen games
    rng.shuffle(game_samples)
    n_val_games = max(1, int(round(len(game_samples) * val_games_ratio))) if len(game_samples) > 1 else 0
    val_rows = [row for g in game_samples[:n_val_games] for row in g]
    train_rows = [row for g in game_samples[n_val_games:] for row in g]
    rng.shuffle(train_rows)

    # Add same-ECO opening/positional pairs for PRH semantic clustering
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Tribui27 Chess SFT + PRH datasets")
    parser.add_argument("--input", type=str, required=True, help="Path to .zip (no-sleep.zip), .pgn, or .jsonl")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--player", type=str, default="Tribui27", help="Player name in PGN (empty = both)")
    parser.add_argument("--result_filter", type=str, default="win_draw", choices=["all", "win_draw", "win"])
    parser.add_argument("--val_games_ratio", type=float, default=0.08)
    parser.add_argument("--no_legal_hint", action="store_true", help="Omit Legal UCI move list from prompt")
    parser.add_argument("--max_pairs", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = prepare_chess_datasets(
        input_path=args.input,
        out_dir=args.out_dir,
        player=args.player,
        result_filter=args.result_filter,
        val_games_ratio=args.val_games_ratio,
        include_legal=not args.no_legal_hint,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )
    print(
        f"[chess-prep] Games={stats['games_used']} | "
        f"Train={stats['train_samples']} | Val={stats['val_samples']} | "
        f"PRH pairs={stats['good_view_pairs']}"
    )


if __name__ == "__main__":
    main()
