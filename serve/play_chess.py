"""Interactive Chess CLI & AI-vs-AI arena for MiniMind-PRH (Tribui27 style).

Supports:
- Playing interactively against the model (accepts UCI like `e2e4` or SAN like `Nf3`).
- Displaying the model's adaptive `<think>...</think>` trace on every turn.
- Guaranteeing 100% legal moves via `predict_chess_move` ranked legal fallback.
- Non-interactive `--ai_vs_ai <plies>` mode for quick self-play demos.
"""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chess
import chess.pgn
import torch
from transformers import AutoTokenizer

from eval.eval_chess import predict_chess_move, resolve_device
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH


def ai_choose_move(
    model: MiniMindPRH,
    tok,
    board: chess.Board,
    device: torch.device,
) -> tuple[str, chess.Move, list[tuple[str, float]]]:
    """Return (think_text, chosen_legal_move, top_ranked_moves)."""
    think_text, gen_uci, ranked = predict_chess_move(model, tok, board, device, include_legal=True)
    legal_set = {m.uci() for m in board.legal_moves}
    if gen_uci in legal_set:
        # Prefer ranked[0] if greedy failed; if greedy is legal, still keep top ranked when greedy matches or use ranked[0]
        chosen_uci = ranked[0][0] if ranked else gen_uci
    else:
        chosen_uci = ranked[0][0] if ranked else next(iter(legal_set))
    return think_text, chess.Move.from_uci(chosen_uci), ranked


def play_self_demo(
    model: MiniMindPRH,
    tok,
    device: torch.device,
    plies: int = 8,
    start_fen: str | None = None,
) -> chess.Board:
    board = chess.Board(start_fen) if start_fen else chess.Board()
    for step in range(1, plies + 1):
        if board.is_game_over():
            break
        turn_label = "White" if board.turn == chess.WHITE else "Black"
        think_text, move, ranked = ai_choose_move(model, tok, board, device)
        san = board.san(move)
        board.push(move)
        print(f"[{step}. {turn_label}] <think>{think_text or '(none)'}</think>")
        print(f"  -> Move: {san} ({move.uci()}) | Top-3: {[(m, round(s, 2)) for m, s in ranked[:3]]}\n")
    print(board)
    print("Result:", board.result() if board.is_game_over() else "*")
    return board


def play_interactive(
    model: MiniMindPRH,
    tok,
    device: torch.device,
    play_as: str = "white",
    save_pgn: str | None = None,
) -> None:
    board = chess.Board()
    game = chess.pgn.Game()
    node = game
    human_color = chess.WHITE if play_as.lower().startswith("w") else chess.BLACK
    game.headers["White"] = "You" if human_color == chess.WHITE else "MiniMind-Tribui27"
    game.headers["Black"] = "MiniMind-Tribui27" if human_color == chess.WHITE else "You"

    print(board)
    print("\nNhập nước đi bằng UCI (vd: e2e4) hoặc SAN (vd: Nf3), gõ 'quit' để thoát.\n")

    while not board.is_game_over():
        if board.turn == human_color:
            raw = input("Bạn đi > ").strip()
            if raw.lower() in ("quit", "exit", "q"):
                break
            try:
                try:
                    move = board.parse_san(raw)
                except ValueError:
                    move = chess.Move.from_uci(raw)
                if move not in board.legal_moves:
                    print("Nước đi không hợp lệ! Thử lại.")
                    continue
            except ValueError:
                print("Không hiểu nước đi (dùng UCI như e2e4 hoặc SAN như Nf3).")
                continue
            board.push(move)
            node = node.add_variation(move)
        else:
            think_text, move, ranked = ai_choose_move(model, tok, board, device)
            san = board.san(move)
            board.push(move)
            node = node.add_variation(move)
            print(f"\n🤖 [Tribui27-AI <think>]: {think_text or '(none)'}")
            print(f"♟️  AI đi: {san} ({move.uci()}) | Top-3: {[(m, round(s, 2)) for m, s in ranked[:3]]}\n")
        print(board)
        print()

    game.headers["Result"] = board.result() if board.is_game_over() else "*"
    print(f"\nKết thúc ván cờ: {game.headers['Result']}")
    if save_pgn:
        Path(save_pgn).write_text(str(game), encoding="utf-8")
        print(f"Đã lưu PGN tại: {save_pgn}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Chess against MiniMind-PRH (Tribui27)")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--play_as", type=str, default="white", choices=["white", "black"])
    parser.add_argument("--ai_vs_ai", type=int, default=0, help="If >0, play N plies of AI-vs-AI demo")
    parser.add_argument("--fen", type=str, default=None)
    parser.add_argument("--save_pgn", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    args = parser.parse_args()

    device, _, hw_name, backend = resolve_device(args.device)
    print(f"[play-chess] Hardware: {hw_name} | device={device} | backend={backend}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    config = PRHMiniMindConfig(**ckpt["config"])
    model = MiniMindPRH(config)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model = model.to(device).eval()

    if args.ai_vs_ai > 0:
        play_self_demo(model, tok, device, plies=args.ai_vs_ai, start_fen=args.fen)
    else:
        play_interactive(model, tok, device, play_as=args.play_as, save_pgn=args.save_pgn)


if __name__ == "__main__":
    main()
