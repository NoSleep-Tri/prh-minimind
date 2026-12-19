import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import nbformat
import torch

from data.good_views import GoodViewPairDataset, MonolingualDataset, SFTDataset
from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH
from model.prh_losses import LeJEPALoss, sigreg_loss
from scripts.train_tokenizer import train_bpe_tokenizer


def test_parameter_counts():
    cfg_64m = PRHMiniMindConfig.preset("64m")
    model_64m = MiniMindPRH(cfg_64m)
    params_m = model_64m.count_parameters() / 1e6
    assert 60.0 <= params_m <= 75.0, f"Expected ~64M-70M params, got {params_m:.2f}M"


def test_sigreg_distinguishes_gaussian_from_collapse():
    torch.manual_seed(42)
    z_iso = torch.randn(256, 64)
    z_collapsed = torch.ones(256, 64) * 3.0

    loss_iso = sigreg_loss(z_iso, num_slices=128)
    loss_collapsed = sigreg_loss(z_collapsed, num_slices=128)

    assert torch.isfinite(loss_iso) and torch.isfinite(loss_collapsed)
    assert loss_collapsed > loss_iso * 10.0


def test_sigreg_zero_gradient_at_exact_collapse():
    # At an all-zero projection SIGReg is a saddle point with zero gradient,
    # which is why a collapsed projector must be re-initialized (--reset_projector).
    z = torch.zeros(16, 32, requires_grad=True)
    loss = sigreg_loss(z)
    loss.backward()
    assert abs(loss.item() - 3.22) < 0.05
    assert z.grad.abs().max().item() == 0.0


def test_lejepa_good_views_forward_and_backward():
    cfg = PRHMiniMindConfig.preset("tiny_test")
    model = MiniMindPRH(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    v1 = torch.randint(3, cfg.vocab_size, (4, 16))
    v2 = torch.randint(3, cfg.vocab_size, (4, 16))
    m1 = torch.ones_like(v1)
    m2 = torch.ones_like(v2)
    m1[:, -2:] = 0

    out = model.forward_good_views(v1, m1, v2, m2)
    assert torch.isfinite(out["loss"])
    assert out["ntp_loss"] > 0
    assert out["inv_loss"] >= 0
    assert out["sigreg_loss"] >= 0

    optimizer.zero_grad()
    out["loss"].backward()
    optimizer.step()

    # Check generation works with repetition_penalty
    gen = model.generate(v1[:1, :4], max_new_tokens=6, temperature=0.8, repetition_penalty=1.2)
    assert gen.shape[1] >= 5


def test_tokenizer_and_datasets_end_to_end(tmp_path: Path):
    corpus = [
        "Trí tuệ nhân tạo đang thay đổi thế giới.",
        "Artificial intelligence is changing the world.",
        "Mô hình ngôn ngữ nhỏ gọn nhưng mạnh mẽ.",
        "Lightweight language models can be very powerful.",
    ] * 25

    tok_dir = tmp_path / "tok"
    tok = train_bpe_tokenizer(corpus, tok_dir, vocab_size=512, min_frequency=1)
    assert len(tok) <= 512

    pairs_file = tmp_path / "pairs.jsonl"
    pairs_file.write_text(
        json.dumps({"view1": corpus[0], "view2": corpus[1]}, ensure_ascii=False) + "\n"
        + json.dumps({"view1": corpus[2], "view2": corpus[3]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pairs_ds = GoodViewPairDataset(pairs_file, tok, max_len=24)
    assert len(pairs_ds) == 2
    sample = pairs_ds[0]
    assert sample["view1_ids"].shape == (24,)

    sft_file = tmp_path / "sft.jsonl"
    sft_file.write_text(
        json.dumps({"prompt": "Xin chào", "response": "Chào bạn!"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    sft_ds = SFTDataset(sft_file, tok, max_len=64)
    sft_item = sft_ds[0]
    assert (sft_item["labels"] == -100).any()
    assert (sft_item["labels"] != -100).any()

    mono_file = tmp_path / "mono.jsonl"
    mono_file.write_text(
        "\n".join(json.dumps({"text": line}, ensure_ascii=False) for line in corpus[:12]),
        encoding="utf-8",
    )
    packed_ds = MonolingualDataset(mono_file, tok, max_len=32, pack=True)
    assert len(packed_ds) >= 1
    packed_item = packed_ds[0]
    assert packed_item["input_ids"].shape == (32,)
    assert packed_item["attention_mask"].sum().item() == 32

    unpacked_ds = MonolingualDataset(mono_file, tok, max_len=32, pack=False)
    assert len(unpacked_ds) == 12


def test_distillation_kl_loss():
    from trainer.train_distill import distillation_kl_loss

    torch.manual_seed(0)
    student_logits = torch.randn(2, 10, 64, requires_grad=True)
    teacher_logits = torch.randn(2, 10, 64)
    labels = torch.full((2, 10), -100, dtype=torch.long)
    labels[:, 4:] = torch.randint(0, 64, (2, 6))

    kl = distillation_kl_loss(student_logits, teacher_logits, labels, temperature=2.0)
    assert torch.isfinite(kl) and kl > 0
    kl.backward()
    assert student_logits.grad is not None

    cfg = PRHMiniMindConfig.preset("tiny_test")
    m = MiniMindPRH(cfg)
    ids = torch.randint(3, cfg.vocab_size, (2, 8))
    all_masked = torch.full_like(ids, -100)
    out = m(ids, labels=all_masked)
    assert torch.isfinite(out["loss"]) and out["loss"].item() == 0.0


def test_download_distill_helpers(tmp_path: Path):
    from scripts.download_distill_data import (
        build_translation_qa,
        clean_response,
        extract_pair_from_row,
        is_valid_pair,
    )

    raw = "<think>long internal chain of thought...</think>\nĐây là câu trả lời ngắn gọn và chính xác."
    cleaned = clean_response(raw)
    assert "<think>" not in cleaned
    assert cleaned.startswith("Đây là câu trả lời")

    pair_vi = extract_pair_from_row(
        {"instruction_vi": "Giải thích AI", "input_vi": "", "output_vi": "AI là trí tuệ nhân tạo giúp máy tính học hỏi."},
        prefer_lang="vi",
    )
    assert pair_vi is not None and is_valid_pair(*pair_vi)

    pair_msg = extract_pair_from_row(
        {
            "messages": [
                {"role": "user", "content": "What is Python?"},
                {"role": "assistant", "content": "<think>simple</think>Python is a high-level programming language."},
            ]
        },
        prefer_lang="en",
    )
    assert pair_msg is not None
    assert is_valid_pair(pair_msg[0], clean_response(pair_msg[1]))
    assert not is_valid_pair("Hi there friend", "I am Claude, an AI assistant.")

    pairs_file = tmp_path / "pairs.jsonl"
    pairs_file.write_text(
        json.dumps({"view1": "Hôm nay trời rất đẹp và nắng ấm.", "view2": "Today the weather is very nice and sunny."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    t_rows = build_translation_qa(pairs_file, max_samples=5)
    assert len(t_rows) == 1 and "Translate to English:" in t_rows[0]["prompt"]


def test_agent_sft_and_server_helpers(tmp_path: Path):
    from scripts.generate_agent_sft import build_computer_use_samples
    from serve.openai_server import MiniMindEngine, parse_tool_action

    rows = build_computer_use_samples(n_samples=20, seed=7)
    assert len(rows) == 20
    parsed_count = sum(1 for r in rows if parse_tool_action(r["response"]) is not None)
    assert parsed_count >= 16  # 9/10 kinds emit {"name": ..., "args": ...}

    assert parse_tool_action('prefix {"name":"mouse_click","args":{"button":"left","x":10,"y":20}} suffix') == {
        "name": "mouse_click",
        "args": {"button": "left", "x": 10, "y": 20},
    }
    assert parse_tool_action("not json") is None

    # Smoke-test MiniMindEngine chat + embed
    c = ["Xin chào thế giới", "Hello world"] * 15
    tok = train_bpe_tokenizer(c, tmp_path / "tok", vocab_size=512, min_frequency=1)
    cfg = PRHMiniMindConfig.preset("tiny_test")
    cfg.vocab_size = len(tok)
    m = MiniMindPRH(cfg)
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"model": m.state_dict(), "config": cfg.__dict__}, ckpt_path)

    engine = MiniMindEngine(str(ckpt_path), str(tmp_path / "tok"), device="cpu")
    vecs = engine.embed(["Xin chào", "Hello"])
    assert len(vecs) == 2 and len(vecs[0]) == cfg.proj_dim
    reply = engine.chat([{"role": "user", "content": "Xin chào"}], max_tokens=8)
    assert isinstance(reply, str)


def test_chess_prepare_and_eval(tmp_path: Path):
    import zipfile
    from eval.eval_chess import evaluate_chess_split, extract_think_and_move
    from scripts.prepare_chess_data import prepare_chess_datasets

    pgn_content = '''[Event "Live Chess"]
[White "Opponent1"]
[Black "Tribui27"]
[Result "0-1"]
[ECO "B01"]

1. e4 {[%clk 0:10:00]} d5 {[%clk 0:09:59]} 2. exd5 {[%clk 0:09:55]} Qxd5 {[%clk 0:09:30]} 3. Nc3 {[%clk 0:09:50]} Qa5 {[%clk 0:09:20]} 0-1

[Event "Live Chess"]
[White "Tribui27"]
[Black "Opponent2"]
[Result "0-1"]
[ECO "C20"]

1. e4 {[%clk 0:10:00]} e5 {[%clk 0:09:59]} 2. Qh5 {[%clk 0:09:40]} Nc6 {[%clk 0:09:55]} 0-1

[Event "Live Chess"]
[White "Tribui27"]
[Black "Opponent3"]
[Result "1-0"]
[ECO "C25"]

1. e4 {[%clk 0:10:00]} e5 {[%clk 0:09:59]} 2. Nc3 {[%clk 0:09:58]} Nf6 {[%clk 0:09:56]} 1-0
'''
    zip_path = tmp_path / "test_chess.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("games.pgn", pgn_content)

    out_dir = tmp_path / "chess_out"
    stats = prepare_chess_datasets(
        zip_path,
        out_dir,
        player="Tribui27",
        result_filter="all",
        val_games_ratio=0.34,
    )
    # All 3 games for Tribui27 (3 + 2 + 2 = 7 moves across wins and losses)
    assert stats["games_used"] == 3
    assert stats["train_samples"] + stats["val_samples"] == 7
    assert stats["budgets"]["fast"] >= 1 and stats["budgets"]["deep"] >= 1

    train_rows = [json.loads(l) for l in Path(stats["train_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in Path(stats["val_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert all("<think>" in r["response"] and "</think>" in r["response"] for r in train_rows)
    assert all("Pieces: W[" in r["prompt"] and "B[" in r["prompt"] for r in train_rows)
    th, mv = extract_think_and_move("<think>Thế cờ đơn giản (20 nước). Đi nhanh d5 (d7d5).</think>\nd7d5")
    assert th == "Thế cờ đơn giản (20 nước). Đi nhanh d5 (d7d5)." and mv == "d7d5"

    corpus = [r["prompt"] + " " + r["response"] for r in train_rows + val_rows] * 10
    tok = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512, min_frequency=1)

    cfg = PRHMiniMindConfig.preset("tiny_test")
    cfg.vocab_size = len(tok)
    model = MiniMindPRH(cfg).eval()
    res = evaluate_chess_split(model, tok, stats["val_path"], torch.device("cpu"), max_samples=5)
    assert res["n"] == len(val_rows)
    assert 0.0 <= res["ranked_top1"] <= 1.0

    from serve.play_chess import play_self_demo

    end_board = play_self_demo(model, tok, torch.device("cpu"), plies=2)
    assert len(end_board.move_stack) == 2

    # Winning-side filter when player="" (e.g., gm_endgames.pgn)
    eg_pgn = '''[Event "GM Endgame"]
[White "Hikaru"]
[Black "Opp"]
[Result "1-0"]
[FEN "8/p2rkpR1/1p4p1/7p/1P2p2P/1N4P1/P4PK1/8 w - - 0 38"]
[SetUp "1"]

38. Rg8 Rc7 39. Ra8 1-0
'''
    eg_zip = tmp_path / "eg.zip"
    with zipfile.ZipFile(eg_zip, "w") as zf:
        zf.writestr("gm_endgames.pgn", eg_pgn)
    eg_stats = prepare_chess_datasets(eg_zip, tmp_path / "eg_out", player="", result_filter="win", val_games_ratio=0.0)
    assert eg_stats["train_samples"] == 2  # only White's winning moves (38. Rg8, 39. Ra8)


def test_colab_notebook_valid_json():
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_colab.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    assert len(nb.cells) >= 7


def test_kv_cache_and_static_generate_equivalence(tmp_path: Path):
    import torch.nn.functional as F
    from eval.eval_chess import _score_candidates_prefix_kv

    torch.manual_seed(123)
    cfg = PRHMiniMindConfig.preset("tiny_test")
    model = MiniMindPRH(cfg).eval()
    prompt = torch.randint(3, cfg.vocab_size, (1, 12))

    for rp in (1.0, 1.15):
        out_kv = model.generate(prompt, max_new_tokens=10, temperature=0.0, repetition_penalty=rp)
        out_static = model.generate(
            prompt, max_new_tokens=10, temperature=0.0, repetition_penalty=rp, static_len=32
        )
        assert torch.equal(out_kv, out_static), f"Mismatch for repetition_penalty={rp}"

    # Verify prefix-KV candidate scoring matches full-sequence batched forward
    prefix = [1, 5, 8, 12, 17, 22, 9]
    cands = [
        prefix + [30, 31, 2],
        prefix + [30, 40, 41, 2],
        prefix + [50, 2],
    ]
    ucis = ["a2a3", "a2a4", "e2e4"]
    start_pos = len(prefix) - 1
    kv_scores = dict(
        _score_candidates_prefix_kv(
            model,
            cands,
            ucis,
            start_pos=start_pos,
            pad_id=0,
            device=torch.device("cpu"),
            use_cuda_amp=False,
            amp_dtype=torch.float32,
            chunk_size=2,
        )
    )

    max_len = max(len(s) for s in cands)
    b_ids = torch.zeros((len(cands), max_len), dtype=torch.long)
    b_mask = torch.zeros((len(cands), max_len), dtype=torch.long)
    for i, s in enumerate(cands):
        b_ids[i, : len(s)] = torch.tensor(s)
        b_mask[i, : len(s)] = 1
    logits = model(b_ids, attention_mask=b_mask)["logits"]
    lp = F.log_softmax(logits[:, start_pos:-1, :].float(), dim=-1)
    for i, (uci, seq) in enumerate(zip(ucis, cands)):
        ref = sum(lp[i, pos - start_pos, seq[pos + 1]].item() for pos in range(start_pos, len(seq) - 1))
        assert abs(kv_scores[uci] - ref) < 1e-4, f"Score mismatch for {uci}: {kv_scores[uci]} vs {ref}"


def test_chess_web_lookahead_and_actions(tmp_path: Path):
    import chess
    from serve.chess_web import CHESS_HTML_TEMPLATE, handle_board_action, rerank_with_1ply_lookahead

    assert "prh_chess_action" in CHESS_HTML_TEMPLATE and "/api/action" in CHESS_HTML_TEMPLATE

    # Complex tactical position where c4e6 and c4a6 blunder the bishop for free
    board = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8")
    ranked = [("c4e6", 0.0), ("c4a6", -2.0), ("f1e1", -5.0), ("c4b3", -6.0)]
    chosen, _, note = rerank_with_1ply_lookahead(board, ranked, top_k=4)
    assert chosen in ("f1e1", "c4b3")
    assert "Anti-blunder" in note

    corpus = ["FEN: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 e2e4"] * 10
    tok = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512, min_frequency=1)
    cfg = PRHMiniMindConfig.preset("tiny_test")
    cfg.vocab_size = len(tok)
    model = MiniMindPRH(cfg).eval()

    st = handle_board_action(model, tok, torch.device("cpu"), {"action": "state"})
    assert st["turn"] == "w" and "e2e4" in st["legal_moves"]

    hm = handle_board_action(
        model, tok, torch.device("cpu"), {"action": "human_move", "fen": st["fen"], "move_uci": "e2e4"}
    )
    assert hm["error"] == "" and hm["turn"] == "b"

    bad = handle_board_action(
        model, tok, torch.device("cpu"), {"action": "human_move", "fen": st["fen"], "move_uci": "e2e5"}
    )
    assert bad["error"] != ""

    am = handle_board_action(
        model, tok, torch.device("cpu"), {"action": "ai_move", "fen": hm["fen"], "anti_blunder": True}
    )
    assert am["error"] == "" and am["turn"] == "w" and am["ai_move"] in hm["legal_moves"]


def test_chess_rl_round_and_losses(tmp_path: Path):
    import random
    import chess
    from trainer.train_chess_rl import (
        PreferencePairDataset,
        WeightedSFTDataset,
        build_teacher_rl_sample,
        evaluate_fixed_val,
        harvest_and_grade_round,
        preference_margin_loss,
        sample_prioritized_replay,
        train_rl_round,
        trim_replay_by_rounds,
        weighted_sft_loss,
    )

    class _DummyTeacher:
        def evaluate_move(self, board: chess.Board, student_move: chess.Move, depth: int = 10, multipv: int = 3):
            legal = sorted(board.legal_moves, key=lambda m: m.uci())
            best = legal[0]
            cp_loss = 0 if student_move == best else 250
            return {
                "best_move": best,
                "best_cp": 50,
                "student_cp": 50 - cp_loss,
                "cp_loss": cp_loss,
                "multipv": [(m, 50 - idx * 40) for idx, m in enumerate(legal[:multipv])],
                "refutation_san": "Qxd4" if cp_loss >= 200 else "",
            }

        def choose_sparring_move(self, board: chess.Board, depth: int = 4, skill_level: int = 4) -> chess.Move:
            return sorted(board.legal_moves, key=lambda m: m.uci())[0]

    board = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8")
    rng = random.Random(7)
    sft_rec, prefs = build_teacher_rl_sample(
        board,
        "C50",
        chess.Move.from_uci("c4e6"),
        {
            "best_move": chess.Move.from_uci("f1e1"),
            "best_cp": 40,
            "student_cp": -280,
            "cp_loss": 320,
            "multipv": [(chess.Move.from_uci("f1e1"), 40)],
            "refutation_san": "fxe6",
        },
        rng,
        round_id=8,
        raw_illegal="z9z9",
    )
    assert "fxe6" in sft_rec["response"] and sft_rec["response"].endswith("f1e1")
    assert sft_rec["is_illegal"] is True and sft_rec["round"] == 8
    assert len(prefs) == 2
    pref_rec, illegal_rec = prefs[0], prefs[1]
    assert pref_rec["lose_response"].endswith("c4e6") and pref_rec["pref_weight"] == 2.0
    assert pref_rec["win_response"].endswith("f1e1")
    assert "f1e1" not in pref_rec["win_response"].split("</think>")[0]
    assert illegal_rec["is_illegal"] is True and illegal_rec["lose_response"].endswith("z9z9")

    # Verify inaccuracy (40-150 cp) creates a hard-negative pair with clipped weight
    _, inacc_prefs = build_teacher_rl_sample(
        board,
        "C50",
        chess.Move.from_uci("c4b3"),
        {
            "best_move": chess.Move.from_uci("f1e1"),
            "best_cp": 40,
            "student_cp": -35,
            "cp_loss": 75,
            "multipv": [(chess.Move.from_uci("f1e1"), 40)],
            "refutation_san": "",
        },
        rng,
        round_id=8,
    )
    assert len(inacc_prefs) == 1 and inacc_prefs[0]["pref_weight"] == 0.5

    # Verify 5-round replay window and blunder prioritization
    fake_replay = [{"round": r, "cp_loss": 250 if r % 2 == 0 else 10, "is_illegal": False} for r in range(1, 10)]
    trimmed = trim_replay_by_rounds(fake_replay, cur_round=9, keep_rounds=5)
    assert all(r["round"] >= 5 for r in trimmed)
    picked = sample_prioritized_replay(fake_replay, quota=6, rng=rng, priority_ratio=0.70)
    assert sum(1 for r in picked if r["cp_loss"] >= 80) >= 4

    corpus = [sft_rec["prompt"] + " " + sft_rec["response"], pref_rec["lose_response"]] * 10
    tok = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512, min_frequency=1)
    cfg = PRHMiniMindConfig.preset("tiny_test")
    cfg.vocab_size = len(tok)
    model = MiniMindPRH(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    new_sft, new_pref, h_stats = harvest_and_grade_round(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        teacher=_DummyTeacher(),
        seed_fens=[(board.fen(), "C50")],
        games_per_round=2,
        max_plies=4,
        positions_cap=6,
        teacher_depth=6,
        teacher_multipv=3,
        sparring_skill=2,
        rng=rng,
        round_id=9,
    )
    assert len(new_sft) >= 2 and 0.0 <= h_stats["blunder_rate"] <= 1.0
    assert all(r["round"] == 9 for r in new_sft)

    val_res = evaluate_fixed_val(model, tok, torch.device("cpu"), [(board, "C50")], _DummyTeacher(), depth=6)
    assert val_res["val_positions"] == 1.0 and 0.0 <= val_res["val_acpl"] <= 1000.0

    # Ensure WeightedSFT + weighted Preference loss compute finite gradients
    ws_ds = WeightedSFTDataset(new_sft, tok, max_len=256)
    item = ws_ds[0]
    logits = model(item["input_ids"].unsqueeze(0), attention_mask=item["attention_mask"].unsqueeze(0))["logits"]
    wl = weighted_sft_loss(logits, item["labels"].unsqueeze(0), item["weight"].unsqueeze(0))
    assert torch.isfinite(wl) and wl > 0

    pp_ds = PreferencePairDataset([pref_rec, inacc_prefs[0]], tok, max_len=256)
    p0 = pp_ds[0]
    pl = preference_margin_loss(
        model,
        p0["win_ids"].unsqueeze(0),
        p0["win_mask"].unsqueeze(0),
        p0["win_labels"].unsqueeze(0),
        p0["lose_ids"].unsqueeze(0),
        p0["lose_mask"].unsqueeze(0),
        p0["lose_labels"].unsqueeze(0),
        pair_weights=p0["pref_weight"].unsqueeze(0),
    )
    assert torch.isfinite(pl) and pl > 0

    t_stats, _ = train_rl_round(
        model=model,
        optimizer=opt,
        scaler=scaler,
        tok=tok,
        device=torch.device("cpu"),
        dtype=torch.float32,
        backend="cpu",
        sft_samples=new_sft * 2,
        pref_samples=[pref_rec, inacc_prefs[0]] * 2,
        pairs_loader=None,
        pairs_iter=None,
        max_len=256,
        batch_size=2,
        grad_accum=1,
        pref_weight=0.3,
        pref_every=1,
        prh_every=0,
        inv_weight=1.0,
        sigreg_weight=0.05,
    )
    assert t_stats["steps"] >= 1 and t_stats["loss"] > 0


def test_generate_batch_static_matches_single():
    torch.manual_seed(7)
    cfg = PRHMiniMindConfig.preset("tiny_test")
    model = MiniMindPRH(cfg).eval()
    prompts = [torch.randint(3, cfg.vocab_size, (n,)).tolist() for n in (5, 9, 12)]
    for rp in (1.0, 1.1):
        outs = model.generate_batch_static(
            prompts, max_new_tokens=8, temperature=0.0, repetition_penalty=rp, pad_batch_to=4
        )
        assert len(outs) == 3
        for p, o in zip(prompts, outs):
            ref = model.generate(torch.tensor([p]), max_new_tokens=8, temperature=0.0, repetition_penalty=rp)
            assert o == ref[0, len(p):].tolist()[: len(o)], f"rp={rp}"
