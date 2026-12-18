"""Interactive Web & Colab Chessboard UI for MiniMind-PRH (Tribui27 style).

Supports two zero-setup launch modes:
1) Inline inside a Google Colab cell (no port forwarding needed):
   ```python
   from serve.chess_web import launch_colab_board
   launch_colab_board(ckpt_path=..., tokenizer_dir=...)
   ```
2) Standalone HTTP server (local or tunneled):
   ```bash
   python serve/chess_web.py --ckpt ... --tokenizer_dir ... --port 7860
   ```
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import chess
import torch
from transformers import AutoTokenizer

from eval.eval_chess import predict_chess_move, resolve_device
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def material_score(board: chess.Board, perspective: chess.Color) -> int:
    """Net material balance from `perspective`'s point of view (in pawns)."""
    white = sum(val * len(board.pieces(pt, chess.WHITE)) for pt, val in PIECE_VALUES.items())
    black = sum(val * len(board.pieces(pt, chess.BLACK)) for pt, val in PIECE_VALUES.items())
    diff = white - black
    return diff if perspective == chess.WHITE else -diff


def rerank_with_1ply_lookahead(
    board: chess.Board,
    ranked: list[tuple[str, float]],
    top_k: int | None = None,
) -> tuple[str, list[tuple[str, float]], str]:
    """Filter obvious 1-ply material blunders among the top-K (or all) AI candidates.

    Returns (chosen_uci, scored_candidates, note).
    """
    if not ranked:
        legal = next(iter(board.legal_moves))
        return legal.uci(), [(legal.uci(), 0.0)], ""

    stm = board.turn
    base_mat = material_score(board, stm)
    top_cands = ranked if top_k is None else ranked[: max(1, min(top_k, len(ranked)))]
    evaluated: list[tuple[str, float, int, float]] = []

    for uci, logp in top_cands:
        move = chess.Move.from_uci(uci)
        b1 = board.copy(stack=False)
        b1.push(move)

        if b1.is_checkmate():
            worst_mat = base_mat + 100
        elif b1.is_stalemate() or b1.is_insufficient_material():
            worst_mat = 0
        else:
            # Check opponent's best capture reply (and non-capture worst case = current material)
            cur_mat = material_score(b1, stm)
            worst_mat = cur_mat
            for opp_move in b1.legal_moves:
                if b1.is_capture(opp_move) or opp_move.promotion is not None:
                    b2 = b1.copy(stack=False)
                    b2.push(opp_move)
                    if b2.is_checkmate():
                        worst_mat = base_mat - 100
                        break
                    worst_mat = min(worst_mat, material_score(b2, stm))

        # Penalize moves that drop >= 2 pawns after opponent's immediate reply
        loss_pawns = max(0, base_mat - worst_mat)
        blunder_penalty = 20.0 * loss_pawns if loss_pawns >= 2 else 0.0
        combined = logp - blunder_penalty
        evaluated.append((uci, combined, worst_mat - base_mat, logp))

    evaluated.sort(key=lambda x: x[1], reverse=True)
    best_uci = evaluated[0][0]
    raw_uci = ranked[0][0]
    note = ""
    if best_uci != raw_uci:
        note = f"Anti-blunder đổi {raw_uci} -> {best_uci} (tránh mất chất sau 1 nước phản đòn)"
    return best_uci, [(u, c) for u, c, _, _ in evaluated], note


def _board_payload(
    board: chess.Board,
    think: str = "",
    ai_move: str = "",
    ai_san: str = "",
    top_moves: list[tuple[str, float]] | None = None,
    note: str = "",
    error: str = "",
) -> dict[str, Any]:
    legal = list(board.legal_moves)
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "is_check": board.is_check(),
        "is_game_over": board.is_game_over(),
        "result": board.result() if board.is_game_over() else "*",
        "legal_moves": [m.uci() for m in legal],
        "legal_san": {m.uci(): board.san(m) for m in legal},
        "think": think,
        "ai_move": ai_move,
        "ai_san": ai_san,
        "top_moves": [[m, round(float(s), 3)] for m, s in (top_moves or [])[:5]],
        "note": note,
        "error": error,
    }


def handle_board_action(
    model: MiniMindPRH,
    tok,
    device: torch.device,
    req: dict[str, Any],
) -> dict[str, Any]:
    action = str(req.get("action", "state"))
    fen = str(req.get("fen") or chess.STARTING_FEN)
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return _board_payload(chess.Board(), error=f"FEN không hợp lệ: {exc}")

    if action == "state":
        return _board_payload(board)

    if action == "human_move":
        move_uci = str(req.get("move_uci", "")).strip()
        try:
            move = chess.Move.from_uci(move_uci)
        except ValueError:
            return _board_payload(board, error=f"Nước đi không hợp lệ: {move_uci}")
        if move not in board.legal_moves:
            return _board_payload(board, error=f"Nước đi phạm luật: {move_uci}")
        board.push(move)
        return _board_payload(board)

    if action == "ai_move":
        if board.is_game_over():
            return _board_payload(board)
        anti_blunder = bool(req.get("anti_blunder", True))
        think_text, gen_uci, ranked = predict_chess_move(
            model, tok, board, device, include_legal=True
        )
        legal_set = {m.uci() for m in board.legal_moves}
        note = ""
        if anti_blunder and ranked:
            chosen_uci, adj_ranked, note = rerank_with_1ply_lookahead(board, ranked, top_k=None)
            display_ranked = adj_ranked
        elif ranked:
            chosen_uci = ranked[0][0]
            display_ranked = ranked
        elif gen_uci in legal_set:
            chosen_uci = gen_uci
            display_ranked = [(gen_uci, 0.0)]
        else:
            chosen_uci = next(iter(legal_set))
            display_ranked = [(chosen_uci, 0.0)]

        move = chess.Move.from_uci(chosen_uci)
        san = board.san(move)
        board.push(move)
        return _board_payload(
            board,
            think=think_text,
            ai_move=chosen_uci,
            ai_san=san,
            top_moves=display_ranked,
            note=note,
        )

    return _board_payload(board, error=f"Unknown action: {action}")


CHESS_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PRH-MiniMind Tribui27 Chess</title>
<style>
  :root {
    --bg: #161512;
    --panel: #262421;
    --text: #e8e6e3;
    --muted: #9e9b95;
    --accent: #629924;
    --light-sq: #f0d9b5;
    --dark-sq: #b58863;
    --sel-sq: #f6f669;
    --last-sq: rgba(155, 199, 0, 0.45);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 14px; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  .wrap {
    max-width: 960px; margin: 0 auto;
    display: grid; grid-template-columns: minmax(300px, 460px) 1fr; gap: 18px;
    align-items: start;
  }
  @media (max-width: 760px) { .wrap { grid-template-columns: 1fr; } }
  .board-wrap { position: relative; }
  .board {
    display: grid; grid-template-columns: repeat(8, 1fr);
    width: 100%; aspect-ratio: 1 / 1; border: 3px solid #3c3a37;
    border-radius: 6px; overflow: hidden; user-select: none;
    box-shadow: 0 10px 28px rgba(0,0,0,0.45);
  }
  .sq {
    position: relative; display: flex; align-items: center; justify-content: center;
    cursor: pointer; font-size: clamp(24px, 5vw, 44px); line-height: 1;
  }
  .sq.light { background: var(--light-sq); }
  .sq.dark { background: var(--dark-sq); }
  .sq.last { box-shadow: inset 0 0 0 999px var(--last-sq); }
  .sq.sel { background: var(--sel-sq) !important; }
  .sq.check { background: radial-gradient(circle, #ff3b30 0%, #c82333 70%, transparent 100%) !important; }
  .coord-file {
    position: absolute; bottom: 2px; right: 3px; font-size: 10px; font-weight: 700; opacity: 0.72;
    color: #333; pointer-events: none;
  }
  .coord-rank {
    position: absolute; top: 2px; left: 3px; font-size: 10px; font-weight: 700; opacity: 0.72;
    color: #333; pointer-events: none;
  }
  .sq.dark .coord-file, .sq.dark .coord-rank { color: #f7ebd7; }
  .piece {
    pointer-events: none; z-index: 2;
    transition: transform 0.08s ease;
  }
  .piece.w {
    color: #ffffff;
    text-shadow: 0 1px 2px #000, 0 0 2px #000, 1px 0 0 #222, -1px 0 0 #222, 0 -1px 0 #222;
  }
  .piece.b {
    color: #161616;
    text-shadow: 0 1px 1px rgba(255,255,255,0.28);
  }
  .dot {
    width: 28%; height: 28%; border-radius: 50%;
    background: rgba(20, 85, 30, 0.42); z-index: 3; pointer-events: none;
  }
  .cap-ring {
    position: absolute; inset: 4px; border-radius: 50%;
    border: 4px solid rgba(20, 85, 30, 0.45); z-index: 3; pointer-events: none;
  }
  .panel {
    background: var(--panel); border-radius: 8px; padding: 14px;
    border: 1px solid #35332f; display: flex; flex-direction: column; gap: 12px;
  }
  .title-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .title-row h2 { margin: 0; font-size: 17px; }
  .badge {
    font-size: 12px; padding: 3px 8px; border-radius: 999px;
    background: #35332f; color: #ddd;
  }
  .badge.thinking { background: #9b6b00; color: #fff; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; }
  button, select {
    background: #363430; color: var(--text); border: 1px solid #4d4a44;
    border-radius: 6px; padding: 7px 11px; font-size: 13px; cursor: pointer;
  }
  button.primary { background: var(--accent); border-color: #74b32c; color: #fff; font-weight: 600; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  label.chk { display: flex; align-items: center; gap: 6px; font-size: 13px; color: #d5d2cc; cursor: pointer; }
  .box {
    background: #1d1b19; border: 1px solid #35332f; border-radius: 6px; padding: 10px;
    font-size: 13px; line-height: 1.45;
  }
  .box-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); margin-bottom: 4px; }
  .moves-list {
    max-height: 150px; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 12px; color: #d8d5cf;
  }
  .promo-modal {
    position: absolute; inset: 0; background: rgba(0,0,0,0.65); z-index: 20;
    display: none; align-items: center; justify-content: center;
  }
  .promo-box {
    background: var(--panel); padding: 12px; border-radius: 8px; display: flex; gap: 10px;
    border: 1px solid #555;
  }
  .promo-btn { font-size: 30px; padding: 6px 12px; }
  .note { color: #f0c36d; font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="board-wrap">
    <div id="board" class="board"></div>
    <div id="promoModal" class="promo-modal">
      <div class="promo-box">
        <button class="promo-btn" data-p="q">♛</button>
        <button class="promo-btn" data-p="r">♜</button>
        <button class="promo-btn" data-p="b">♝</button>
        <button class="promo-btn" data-p="n">♞</button>
      </div>
    </div>
  </div>

  <div class="panel">
    <div class="title-row">
      <h2>♟️ Tribui27 PRH-MiniMind</h2>
      <span id="statusBadge" class="badge">Sẵn sàng</span>
    </div>

    <div class="controls">
      <button class="primary" id="btnNew">Ván mới</button>
      <button id="btnUndo">Đi lại</button>
      <button id="btnFlip">Đổi góc nhìn</button>
      <button id="btnAiMove">AI đi 1 nước</button>
      <select id="selSide" title="Chọn phe của bạn">
        <option value="w" selected>Bạn cầm Trắng</option>
        <option value="b">Bạn cầm Đen</option>
        <option value="none">Xem AI tự đấu</option>
      </select>
    </div>

    <label class="chk">
      <input type="checkbox" id="chkAntiBlunder" checked />
      Chống hớ quân 1-ply (lấy ý tưởng từ chess-self-learning-engine)
    </label>

    <div class="box">
      <div class="box-label">Suy nghĩ của AI (&lt;think&gt;)</div>
      <div id="thinkBox" style="min-height: 44px; color: #f4f1ea;">Hãy đi một nước để bắt đầu!</div>
      <div id="noteBox" class="note" style="margin-top:6px;"></div>
    </div>

    <div class="box">
      <div class="box-label">Top ứng viên nước hợp lệ</div>
      <div id="topMovesBox" style="font-family: ui-monospace, monospace; font-size: 12px; color: #c7e0a5;">—</div>
    </div>

    <div class="box">
      <div class="box-label">Lịch sử nước đi</div>
      <div id="historyBox" class="moves-list">Chưa có nước nào.</div>
    </div>

    <div class="box">
      <div class="box-label">FEN hiện tại</div>
      <div id="fenBox" style="font-family: ui-monospace, monospace; font-size: 11px; word-break: break-all; color: var(--muted);"></div>
    </div>
  </div>
</div>

<script>
const PIECE_GLYPH = {
  K: "\u265A", Q: "\u265B", R: "\u265C", B: "\u265D", N: "\u265E", P: "\u265F",
  k: "\u265A", q: "\u265B", r: "\u265C", b: "\u265D", n: "\u265E", p: "\u265F"
};
const FILES = ["a","b","c","d","e","f","g","h"];
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

let state = {
  fen: START_FEN,
  turn: "w",
  is_check: false,
  is_game_over: false,
  result: "*",
  legal_moves: [],
  legal_san: {},
  think: "",
  top_moves: [],
  note: ""
};
let flipped = false;
let selectedSq = null;
let lastMove = null;
let history = [];
let fenStack = [];
let busy = false;
let pendingPromo = null;

async function callBackend(payload) {
  if (window.google && window.google.colab && window.google.colab.kernel) {
    const res = await window.google.colab.kernel.invokeFunction(
      "prh_chess_action", [JSON.stringify(payload)], {}
    );
    return res.data["application/json"];
  }
  const resp = await fetch("/api/action", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return await resp.json();
}

function parseBoard(fen) {
  const rows = fen.split(" ")[0].split("/");
  const grid = [];
  for (let r = 0; r < 8; r++) {
    const row = [];
    for (const ch of rows[r]) {
      if (ch >= "1" && ch <= "8") {
        for (let k = 0; k < Number(ch); k++) row.push(null);
      } else {
        row.push(ch);
      }
    }
    grid.push(row);
  }
  return grid;
}

function setBusy(v, msg) {
  busy = v;
  const badge = document.getElementById("statusBadge");
  badge.className = v ? "badge thinking" : "badge";
  if (msg) {
    badge.textContent = msg;
  } else if (state.is_game_over) {
    badge.textContent = "Kết thúc: " + state.result;
  } else {
    badge.textContent = (state.turn === "w" ? "Lượt Trắng" : "Lượt Đen") + (state.is_check ? " (Chiếu!)" : "");
  }
  document.getElementById("btnAiMove").disabled = v || state.is_game_over;
}

function render() {
  const boardEl = document.getElementById("board");
  boardEl.innerHTML = "";
  const grid = parseBoard(state.fen);

  const legalTargets = new Set();
  if (selectedSq) {
    for (const uci of state.legal_moves) {
      if (uci.slice(0, 2) === selectedSq) legalTargets.add(uci.slice(2, 4));
    }
  }

  for (let vr = 0; vr < 8; vr++) {
    for (let vc = 0; vc < 8; vc++) {
      const r = flipped ? 7 - vr : vr;
      const c = flipped ? 7 - vc : vc;
      const sqName = FILES[c] + String(8 - r);
      const isLight = (r + c) % 2 === 0;
      const piece = grid[r][c];

      const sq = document.createElement("div");
      sq.className = "sq " + (isLight ? "light" : "dark");
      if (lastMove && (lastMove.slice(0,2) === sqName || lastMove.slice(2,4) === sqName)) {
        sq.classList.add("last");
      }
      if (selectedSq === sqName) sq.classList.add("sel");
      if (state.is_check && piece && ((state.turn === "w" && piece === "K") || (state.turn === "b" && piece === "k"))) {
        sq.classList.add("check");
      }

      if (vr === 7) {
        const cf = document.createElement("span");
        cf.className = "coord-file";
        cf.textContent = FILES[c];
        sq.appendChild(cf);
      }
      if (vc === 0) {
        const cr = document.createElement("span");
        cr.className = "coord-rank";
        cr.textContent = String(8 - r);
        sq.appendChild(cr);
      }

      if (piece) {
        const sp = document.createElement("span");
        sp.className = "piece " + (piece === piece.toUpperCase() ? "w" : "b");
        sp.textContent = PIECE_GLYPH[piece];
        sq.appendChild(sp);
      }

      if (legalTargets.has(sqName)) {
        const mark = document.createElement("div");
        mark.className = piece ? "cap-ring" : "dot";
        sq.appendChild(mark);
      }

      sq.addEventListener("click", () => onSquareClick(sqName, piece));
      boardEl.appendChild(sq);
    }
  }

  document.getElementById("fenBox").textContent = state.fen;
  document.getElementById("thinkBox").textContent = state.think || "(Chưa có suy nghĩ mới)";
  document.getElementById("noteBox").textContent = state.note || "";
  document.getElementById("topMovesBox").textContent =
    (state.top_moves && state.top_moves.length)
      ? state.top_moves.map(([m, s]) => `${m} (${s})`).join("  |  ")
      : "—";

  const hLines = [];
  for (let i = 0; i < history.length; i += 2) {
    const n = (i / 2) + 1;
    hLines.push(`${n}. ${history[i]}${history[i+1] ? "   " + history[i+1] : ""}`);
  }
  document.getElementById("historyBox").textContent = hLines.length ? hLines.join("\n") : "Chưa có nước nào.";
  setBusy(busy);
}

async function onSquareClick(sqName, piece) {
  if (busy || state.is_game_over) return;
  const side = document.getElementById("selSide").value;
  if (side !== "none" && state.turn !== side) return;

  if (selectedSq) {
    const matches = state.legal_moves.filter(u => u.slice(0,2) === selectedSq && u.slice(2,4) === sqName);
    if (matches.length === 1) {
      await playHumanMove(matches[0]);
      return;
    }
    if (matches.length > 1) {
      pendingPromo = { from: selectedSq, to: sqName };
      document.getElementById("promoModal").style.display = "flex";
      return;
    }
  }

  if (piece) {
    const pColor = piece === piece.toUpperCase() ? "w" : "b";
    if (pColor === state.turn && (side === "none" || side === pColor)) {
      selectedSq = (selectedSq === sqName) ? null : sqName;
      render();
      return;
    }
  }
  selectedSq = null;
  render();
}

async function playHumanMove(uci) {
  const prevFen = state.fen;
  const san = state.legal_san[uci] || uci;
  selectedSq = null;
  setBusy(true, "Đang đi...");
  const next = await callBackend({ action: "human_move", fen: state.fen, move_uci: uci });
  if (next.error) {
    alert(next.error);
    setBusy(false);
    return;
  }
  fenStack.push({ fen: prevFen, lastMove });
  history.push(san);
  lastMove = uci;
  state = Object.assign(state, next);
  setBusy(false);
  render();

  const side = document.getElementById("selSide").value;
  if (!state.is_game_over && side !== "none" && state.turn !== side) {
    await triggerAiMove();
  }
}

async function triggerAiMove() {
  if (busy || state.is_game_over) return;
  const prevFen = state.fen;
  setBusy(true, "AI đang suy nghĩ...");
  render();
  const anti = document.getElementById("chkAntiBlunder").checked;
  const next = await callBackend({ action: "ai_move", fen: state.fen, anti_blunder: anti });
  if (next.error) {
    alert(next.error);
    setBusy(false);
    render();
    return;
  }
  fenStack.push({ fen: prevFen, lastMove });
  if (next.ai_san) history.push(next.ai_san);
  if (next.ai_move) lastMove = next.ai_move;
  state = Object.assign(state, next);
  setBusy(false);
  render();
}

document.querySelectorAll(".promo-btn").forEach(btn => {
  btn.addEventListener("click", async () => {
    document.getElementById("promoModal").style.display = "none";
    if (!pendingPromo) return;
    const uci = pendingPromo.from + pendingPromo.to + btn.dataset.p;
    pendingPromo = null;
    await playHumanMove(uci);
  });
});

document.getElementById("btnNew").addEventListener("click", async () => {
  selectedSq = null; lastMove = null; history = []; fenStack = [];
  setBusy(true, "Tạo ván mới...");
  const next = await callBackend({ action: "state", fen: START_FEN });
  state = Object.assign(state, next);
  setBusy(false);
  render();
  if (document.getElementById("selSide").value === "b") {
    await triggerAiMove();
  }
});

document.getElementById("btnUndo").addEventListener("click", async () => {
  if (busy || !fenStack.length) return;
  const prev = fenStack.pop();
  history.pop();
  const side = document.getElementById("selSide").value;
  if (side !== "none" && fenStack.length && prev) {
    // Also undo AI reply so it's human's turn again
    const prev2 = fenStack.pop();
    history.pop();
    lastMove = prev2.lastMove;
    const next = await callBackend({ action: "state", fen: prev2.fen });
    state = Object.assign(state, next);
  } else {
    lastMove = prev.lastMove;
    const next = await callBackend({ action: "state", fen: prev.fen });
    state = Object.assign(state, next);
  }
  selectedSq = null;
  render();
});

document.getElementById("btnFlip").addEventListener("click", () => {
  flipped = !flipped;
  render();
});

document.getElementById("btnAiMove").addEventListener("click", triggerAiMove);
document.getElementById("selSide").addEventListener("change", (e) => {
  flipped = (e.target.value === "b");
  render();
});

(async () => {
  const init = await callBackend({ action: "state", fen: START_FEN });
  state = Object.assign(state, init);
  render();
})();
</script>
</body>
</html>
"""


def _load_model_and_tok(ckpt_path: str, tokenizer_dir: str, device_name: str = "auto"):
    device, _, hw_name, backend = resolve_device(device_name)
    print(f"[chess-web] Hardware: {hw_name} | device={device} | backend={backend}")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = PRHMiniMindConfig(**ckpt["config"])
    model = MiniMindPRH(config)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model = model.to(device).eval()
    return model, tok, device


def launch_colab_board(
    ckpt_path: str,
    tokenizer_dir: str,
    device: str = "auto",
) -> None:
    """Display the interactive chessboard directly inside a Google Colab cell output."""
    from IPython.display import HTML, JSON, display  # type: ignore
    from google.colab import output  # type: ignore

    model, tok, dev = _load_model_and_tok(ckpt_path, tokenizer_dir, device_name=device)
    lock = threading.Lock()

    def _colab_callback(payload_json: str):
        req = json.loads(payload_json)
        with lock:
            res = handle_board_action(model, tok, dev, req)
        return JSON(res)

    output.register_callback("prh_chess_action", _colab_callback)
    display(HTML(CHESS_HTML_TEMPLATE))


def create_server(
    model: MiniMindPRH,
    tok,
    device: torch.device,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class ChessHandler(BaseHTTPRequestHandler):
        def _send(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", CHESS_HTML_TEMPLATE.encode("utf-8"))
            else:
                self._send(404, "text/plain; charset=utf-8", b"Not Found")

        def do_POST(self) -> None:
            if self.path != "/api/action":
                self._send(404, "application/json", b'{"error":"Not Found"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send(400, "application/json", b'{"error":"Invalid JSON"}')
                return
            with lock:
                res = handle_board_action(model, tok, device, req)
            self._send(200, "application/json; charset=utf-8", json.dumps(res, ensure_ascii=False).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), ChessHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Web Chessboard for MiniMind-PRH")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    args = parser.parse_args()

    model, tok, dev = _load_model_and_tok(args.ckpt, args.tokenizer_dir, device_name=args.device)
    srv = create_server(model, tok, dev, host=args.host, port=args.port)
    print(f"[chess-web] Open http://{args.host}:{args.port} to play against Tribui27 MiniMind-PRH")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[chess-web] Stopped.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
