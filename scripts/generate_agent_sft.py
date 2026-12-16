"""Generate bilingual (VI+EN) Agent & Tool-Use SFT data for computer-use-rs & ai-intelligence-lab.

Produces ``agent_sft.jsonl`` compatible with ``SFTDataset`` / ``train_distill.py``,
teaching MiniMind-PRH (or any student model) to emit strict JSON tool calls
matching the 12 tools in ``NoSleep-Tri/computer-use-rs`` and the JSON routing
schemas in ``NoSleep-Tri/ai-intelligence-lab``.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

AGENT_SYSTEM_PROMPT = (
    "Bạn là AI Agent song ngữ Việt-Anh có khả năng điều khiển máy tính qua computer-use-rs "
    "và điều hướng tài liệu qua ai-intelligence-lab. Chỉ trả về đúng 1 JSON hợp lệ."
)


def _fmt_action(name: str, args: dict[str, Any]) -> str:
    return json.dumps({"name": name, "args": args}, ensure_ascii=False)


def _random_text_to_type(rng: random.Random) -> str:
    verbs = ["echo", "cat", "ls", "python3", "cargo", "git", "curl", "mkdir", "grep", "cd"]
    words = [
        "hello", "vietnam", "hanoi", "saigon", "minimind", "agent", "test", "world",
        "xin chao", "bao cao", "du lieu", "may tinh", "tri tue nhan tao", "hom nay",
        "main.py", "Cargo.toml", "config.json", "readme.md", "run_server", "status",
    ]
    kind = rng.randint(0, 4)
    if kind == 0:
        return f"{rng.choice(verbs)} {' '.join(rng.sample(words, k=rng.randint(2, 3)))}"
    if kind == 1:
        return f"{rng.choice(words)} {rng.choice(words)} {rng.randint(10, 999)}"
    if kind == 2:
        return f"https://example.com/{rng.choice(words).replace(' ', '-')}/{rng.randint(1, 99)}"
    if kind == 3:
        return f"{rng.choice(words)}@{rng.choice(['gmail.com', 'work.vn', 'dev.io'])}".replace(" ", "")
    return f"{rng.choice(words)} - {rng.choice(words)}"


def build_computer_use_samples(n_samples: int = 4000, seed: int = 42) -> list[dict[str, str]]:
    """Synthesize diverse bilingual instructions mapped to exact computer-use-rs JSON actions."""
    rng = random.Random(seed)
    samples: list[dict[str, str]] = []

    combos = [
        (["ctrl", "c"], "copy / sao chép", "Copy the selected text"),
        (["ctrl", "v"], "paste / dán", "Paste from clipboard"),
        (["ctrl", "s"], "lưu file (save)", "Save the current file"),
        (["ctrl", "a"], "chọn tất cả", "Select all content"),
        (["ctrl", "z"], "hoàn tác (undo)", "Undo the last action"),
        (["alt", "tab"], "chuyển cửa sổ", "Switch to the previous window"),
        (["ctrl", "t"], "mở tab mới", "Open a new browser tab"),
        (["ctrl", "w"], "đóng tab hiện tại", "Close the active tab"),
        (["ctrl", "f"], "tìm kiếm trên trang", "Find in page"),
    ]
    single_keys = ["enter", "escape", "tab", "space", "backspace", "up", "down", "left", "right", "f5", "delete"]
    buttons = [("left", "chuột trái"), ("right", "chuột phải"), ("middle", "chuột giữa")]

    for i in range(n_samples):
        kind = i % 10
        x = rng.randint(10, 1910)
        y = rng.randint(10, 1070)

        if kind == 0:
            prompt = rng.choice([
                "Chụp ảnh màn hình hiện tại.",
                "Chụp màn hình giúp tôi.",
                "Take a screenshot of the current screen (1280x720).",
                "Xem màn hình đang hiển thị gì.",
            ])
            resp = _fmt_action("screenshot", {"max_width": 1280, "max_height": 720})
        elif kind == 1:
            prompt = rng.choice([
                "Lấy kích thước màn hình hiện tại.",
                "Kiểm tra độ phân giải màn hình.",
                "What is the current screen resolution?",
            ])
            resp = _fmt_action("screen_size", {})
        elif kind == 2:
            btn, btn_vi = rng.choice(buttons)
            prompt = rng.choice([
                f"Nhấn {btn_vi} tại tọa độ ({x}, {y}).",
                f"Bấm {btn_vi} vào vị trí ({x}, {y}).",
                f"Click {btn} mouse button at ({x}, {y}).",
            ])
            resp = _fmt_action("mouse_click", {"button": btn, "x": x, "y": y, "hold_ms": 30})
        elif kind == 3:
            prompt = rng.choice([
                f"Di chuyển con trỏ chuột tới ({x}, {y}).",
                f"Đưa chuột đến vị trí ({x}, {y}).",
                f"Move the mouse cursor to absolute position ({x}, {y}).",
            ])
            resp = _fmt_action("mouse_move_abs", {"x": x, "y": y})
        elif kind == 4:
            dx = rng.randint(-300, 300)
            dy = rng.randint(-200, 200)
            prompt = rng.choice([
                f"Xoay chuột tương đối theo vector (dx={dx}, dy={dy}).",
                f"Move mouse relatively by dx={dx}, dy={dy}.",
            ])
            resp = _fmt_action("mouse_move_rel", {"dx": dx, "dy": dy, "steps": 8, "duration_ms": 80})
        elif kind == 5:
            mag = rng.randint(1, 15)
            is_down = rng.choice([True, False])
            delta = -mag if is_down else mag
            if is_down:
                prompt = rng.choice([
                    f"Cuộn chuột xuống {mag} nấc.",
                    f"Cuộn trang xuống dưới {mag} lần.",
                    f"Lăn chuột xuống dưới {mag} dòng.",
                    f"Scroll mouse wheel down by {mag}.",
                ])
            else:
                prompt = rng.choice([
                    f"Cuộn chuột lên {mag} nấc.",
                    f"Cuộn trang lên trên {mag} lần.",
                    f"Lăn chuột lên trên {mag} dòng.",
                    f"Scroll mouse wheel up by {mag}.",
                ])
            resp = _fmt_action("mouse_scroll", {"delta": delta})
        elif kind == 6:
            txt = _random_text_to_type(rng)
            prompt = rng.choice([
                f"Gõ đoạn văn bản: {txt}",
                f"Gõ đoạn text: {txt}",
                f"Nhập nội dung: {txt}",
                f"Type the text: {txt}",
                f"Type: {txt}",
            ])
            resp = _fmt_action("type_text", {"text": txt, "interval_ms": 15})
        elif kind == 7:
            k = rng.choice(single_keys)
            prompt = rng.choice([
                f"Nhấn phím {k}.",
                f"Bấm phím {k} giùm tôi.",
                f"Press the {k} key.",
            ])
            resp = _fmt_action("key_tap", {"key": k, "hold_ms": 30})
        elif kind == 8:
            keys, vi_desc, en_desc = rng.choice(combos)
            prompt = rng.choice([
                f"Thực hiện tổ hợp phím để {vi_desc}.",
                f"Bấm phím tắt {vi_desc}.",
                f"{en_desc} using keyboard shortcut.",
            ])
            resp = _fmt_action("key_combo", {"keys": keys, "hold_ms": 40})
        else:
            nav_choice = rng.randint(0, 3)
            sec_id = f"sec_{rng.randint(1, 200)}"
            if nav_choice == 0:
                prompt = f"Tài liệu hiện tại đã đủ thông tin để trả lời chưa? (section {sec_id})"
                resp = json.dumps({"type": "sufficient", "reason": "Loaded sections contain the exact answer."}, ensure_ascii=False)
            elif nav_choice == 1:
                prompt = f"Mở rộng phần cha của mục {sec_id} để xem ngữ cảnh."
                resp = json.dumps({"type": "expand_parent", "section_id": sec_id}, ensure_ascii=False)
            elif nav_choice == 2:
                prompt = f"Đọc các mục con bên trong {sec_id}."
                resp = json.dumps({"type": "read_children", "section_id": sec_id}, ensure_ascii=False)
            else:
                ids = [f"sec_{rng.randint(1, 100)}", f"sec_{rng.randint(101, 200)}"]
                prompt = f"Chọn tối đa 2 section phù hợp nhất cho câu hỏi tài liệu."
                resp = json.dumps(ids, ensure_ascii=False)

        samples.append({"system": AGENT_SYSTEM_PROMPT, "prompt": prompt, "response": resp})

    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Agent SFT JSONL for computer-use-rs & ai-intelligence-lab")
    parser.add_argument("--out_jsonl", type=str, required=True)
    parser.add_argument("--num_synthetic", type=int, default=6000)
    parser.add_argument("--include_hf_tools", action="store_true", help="Also stream HF tool-use datasets")
    parser.add_argument("--max_hf_tools", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = build_computer_use_samples(n_samples=args.num_synthetic, seed=args.seed)

    if args.include_hf_tools:
        from scripts.download_distill_data import collect_from_sources

        hf_rows = collect_from_sources(
            [
                "5CD-AI/Vietnamese-Locutusque-function-calling-chatml-gg-translated",
                "AmanPriyanshu/tool-reasoning-sft-TOOLS-toolace-sft-tool-use-agent-data-cleaned-rectified",
            ],
            target_count=args.max_hf_tools,
            prefer_lang="vi",
            max_prompt_chars=800,
            max_resp_chars=1200,
        )
        rows.extend(hf_rows)

    rng = random.Random(args.seed)
    rng.shuffle(rows)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[agent-sft] Wrote {len(rows)} agent/tool-use samples -> {out_path}")


if __name__ == "__main__":
    main()
