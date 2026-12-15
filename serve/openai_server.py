"""Zero-dependency OpenAI-compatible HTTP server for MiniMind-PRH.

Exposes:
- ``POST /v1/chat/completions`` (connects directly to ``ai-intelligence-lab`` OpenAiCompatClient)
- ``POST /v1/embeddings`` (returns normalized PRH semantic embeddings from ``model.proj``)
- ``GET /health``
"""

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model.config import PRHMiniMindConfig
from model.minimind import MiniMindPRH


def parse_tool_action(text: str) -> dict[str, Any] | None:
    """Extract a computer-use-rs JSON action ``{"name": ..., "args": ...}`` from model output."""
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and isinstance(obj.get("name"), str):
        args = obj.get("args")
        return {"name": obj["name"], "args": args if isinstance(args, dict) else {}}
    return None


class MiniMindEngine:
    def __init__(self, ckpt_path: str, tokenizer_dir: str, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.config = PRHMiniMindConfig(**ckpt["config"])
        self.model = MiniMindPRH(self.config)
        self.model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 192,
        temperature: float = 0.4,
        repetition_penalty: float = 1.2,
    ) -> str:
        sys_txt = "Bạn là trợ lý AI song ngữ Việt-Anh thông minh, trả lời chính xác, tự nhiên và súc tích."
        parts = ["<|bos|>"]
        has_system = any(m.get("role") == "system" for m in messages)
        if not has_system:
            parts.append(f"<|system|>{sys_txt}")
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                parts.append(f"<|system|>{content}")
            elif role == "assistant":
                parts.append(f"<|assistant|>{content}<|eos|>")
            else:
                parts.append(f"<|user|>{content}")
        parts.append("<|assistant|>")
        prompt_str = "".join(parts)

        ids = self.tok(prompt_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        out = self.model.generate(
            ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=repetition_penalty,
        )
        return self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    @torch.no_grad()
    def embed(self, texts: list[str]) -> list[list[float]]:
        bos = self.tok.bos_token or ""
        eos = self.tok.eos_token or ""
        enc = self.tok(
            [f"{bos}{t}{eos}" for t in texts],
            max_length=256,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        out = self.model(
            enc["input_ids"].to(self.device),
            attention_mask=enc["attention_mask"].to(self.device),
        )
        vecs = F.normalize(out["proj"].float(), dim=-1).cpu().tolist()
        return vecs


def make_handler(engine: MiniMindEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": "prh-minimind"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path == "/v1/chat/completions":
                messages = body.get("messages", [])
                temp = float(body.get("temperature", 0.4))
                max_tok = int(body.get("max_tokens", 192))
                reply = engine.chat(messages, max_tokens=max_tok, temperature=temp)
                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{int(time.time())}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": body.get("model", "prh-minimind"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
            elif self.path == "/v1/embeddings":
                inp = body.get("input", [])
                texts = [inp] if isinstance(inp, str) else list(inp)
                vecs = engine.embed(texts)
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"object": "embedding", "index": i, "embedding": v}
                            for i, v in enumerate(vecs)
                        ],
                        "model": body.get("model", "prh-minimind"),
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for MiniMind-PRH")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--tokenizer_dir", type=str, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    engine = MiniMindEngine(args.ckpt, args.tokenizer_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[serve] MiniMind-PRH OpenAI API listening on http://{args.host}:{args.port}/v1")
    server.serve_forever()


if __name__ == "__main__":
    main()
