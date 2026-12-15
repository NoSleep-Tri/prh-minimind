"""Interactive Computer-Use loop bridging MiniMind-PRH to computer-use-rs (TCP RT IPC)."""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.generate_agent_sft import AGENT_SYSTEM_PROMPT
from serve.openai_server import MiniMindEngine, parse_tool_action


def run_once(
    engine: MiniMindEngine,
    instruction: str,
    host: str = "127.0.0.1",
    port: int = 7878,
    dry_run: bool = False,
) -> dict | None:
    reply = engine.chat(
        [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        max_tokens=128,
        temperature=0.2,
    )
    action = parse_tool_action(reply)
    print(f"[agent] Model output: {reply}")
    print(f"[agent] Parsed action: {action}")

    if dry_run or action is None:
        return action

    # Import ComputerEnv from sibling computer-use-rs/python if available
    cur_py = Path("/home/antigravity/NoSleep-Tri/computer-use-rs/python")
    if cur_py.exists() and str(cur_py) not in sys.path:
        sys.path.insert(0, str(cur_py))
    from computer_env import ComputerEnv  # type: ignore

    env = ComputerEnv(host=host, port=port)
    try:
        res = env.act(action["name"], action["args"])
        print(f"[agent] computer-use-rt response: {res}")
    finally:
        env.close()
    return action


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MiniMind-PRH agent against computer-use-rs")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--instruction", type=str, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7878)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    engine = MiniMindEngine(args.ckpt, args.tokenizer_dir)
    run_once(engine, args.instruction, host=args.host, port=args.port, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
