"""
server.py — Local Interactive Server for Mini GPT
==================================================
Run: python server.py
     python server.py --port 8888 --checkpoint checkpoints/model.pt

Serves index.html AND exposes live model endpoints backed by your trained
PyTorch checkpoint so the interactive guide can run real inference, inspect
next-token probabilities, and visualize actual attention weights.
"""

import argparse
import json
import os
import time
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

try:
    import torch
    import torch.nn.functional as F
    from model import GPTLanguageModel, count_parameters
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ModelRuntime:
    """Holds the loaded GPT checkpoint and exposes inference + inspection."""

    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.loaded = False
        self.error: str | None = None
        self.device = "cpu"
        self.model = None
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        self.config: dict = {}
        self.vocab_size = 0
        self.params = 0

        if not TORCH_AVAILABLE:
            self.error = "PyTorch is not installed in this Python environment."
            return

        if not os.path.exists(checkpoint_path):
            self.error = f"Checkpoint not found at '{checkpoint_path}'. Run 'python train.py' first."
            return

        self.device = (
            "mps" if torch.backends.mps.is_available() else
            "cuda" if torch.cuda.is_available() else
            "cpu"
        )
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.vocab_size = ckpt["vocab_size"]
        self.stoi = ckpt["stoi"]
        self.itos = ckpt["itos"]
        self.config = ckpt["config"]

        self.model = GPTLanguageModel(vocab_size=self.vocab_size, **self.config).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.params = count_parameters(self.model)
        self.loaded = True

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "checkpoint": self.checkpoint_path,
            "device": self.device,
            "vocab_size": self.vocab_size,
            "params": self.params,
            "config": self.config,
            "error": self.error,
        }

    def _encode_prompt(self, prompt: str) -> tuple[list[int], list[str], list[str]]:
        block_size = self.config.get("block_size", 64)
        skipped = [ch for ch in prompt if ch not in self.stoi]
        valid_chars = [ch for ch in prompt if ch in self.stoi][-block_size:]
        if not valid_chars:
            # Fall back to newline token (or ID 0) so empty prompts still work
            default_id = self.stoi.get("\n", 0)
            return [default_id], [self.itos[default_id]], skipped
        return [self.stoi[ch] for ch in valid_chars], valid_chars, skipped

    def generate(self, prompt: str, max_new_tokens: int = 160, temperature: float = 0.8, top_k: int | None = 40) -> dict:
        if not self.loaded or self.model is None:
            raise RuntimeError(self.error or "Model not loaded")

        max_new_tokens = max(1, min(int(max_new_tokens), 400))
        temperature = max(0.1, min(float(temperature), 2.0))
        top_k_val = int(top_k) if top_k and int(top_k) > 0 else None

        ids, _, skipped = self._encode_prompt(prompt)
        ctx = torch.tensor([ids], dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                ctx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k_val,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        new_ids = out[0, len(ids):].tolist()
        generated_text = "".join(self.itos[i] for i in new_ids)
        return {
            "prompt": prompt,
            "generated": generated_text,
            "full_text": prompt + generated_text,
            "new_tokens": len(new_ids),
            "skipped_chars": skipped,
            "elapsed_ms": elapsed_ms,
        }

    def inspect(self, prompt: str, temperature: float = 0.8, top_k: int | None = 40) -> dict:
        if not self.loaded or self.model is None:
            raise RuntimeError(self.error or "Model not loaded")

        temperature = max(0.1, min(float(temperature), 2.0))
        top_k_val = int(top_k) if top_k and int(top_k) > 0 else None

        ids, chars, skipped = self._encode_prompt(prompt)
        ctx = torch.tensor([ids], dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits, _, attentions = self.model(ctx, return_attentions=True)

        last_logits = logits[0, -1, :] / temperature
        if top_k_val is not None:
            v, _ = torch.topk(last_logits, min(top_k_val, last_logits.size(-1)))
            last_logits = last_logits.masked_fill(last_logits < v[-1], float("-inf"))

        probs = F.softmax(last_logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, k=min(8, self.vocab_size))

        top_predictions = [
            {
                "id": int(idx),
                "token": self.itos[int(idx)],
                "prob": round(float(prob), 4),
                "logit": round(float(logits[0, -1, int(idx)]), 3),
            }
            for prob, idx in zip(top_vals.tolist(), top_idx.tolist())
        ]

        # attentions shape: [1, n_layer, n_head, T, T] -> round for compact JSON
        attn_list = [
            [
                [[round(val, 4) for val in row] for row in head]
                for head in layer
            ]
            for layer in attentions[0].cpu().tolist()
        ]

        return {
            "tokens": chars,
            "token_ids": ids,
            "skipped_chars": skipped,
            "top_predictions": top_predictions,
            "attentions": attn_list,
        }


class MiniLLMHandler(SimpleHTTPRequestHandler):
    """Serves static files + /api/* JSON endpoints."""

    def __init__(self, *args, runtime: ModelRuntime, **kwargs):
        self.runtime = runtime
        super().__init__(*args, **kwargs)

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/api/status":
            self._send_json(self.runtime.status())
            return
        super().do_GET()

    def do_POST(self) -> None:
        try:
            data = self._read_json()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/generate":
            try:
                result = self.runtime.generate(
                    prompt=data.get("prompt", "HAMLET:\n"),
                    max_new_tokens=data.get("tokens", 160),
                    temperature=data.get("temperature", 0.8),
                    top_k=data.get("top_k", 40),
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/inspect":
            try:
                result = self.runtime.inspect(
                    prompt=data.get("prompt", "HAMLET:\n"),
                    temperature=data.get("temperature", 0.8),
                    top_k=data.get("top_k", 40),
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Mini GPT interactive guide + live model API")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8888, help="Port to listen on (default: 8888)")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt", help="Path to trained checkpoint")
    args = parser.parse_args()

    runtime = ModelRuntime(args.checkpoint)
    handler = partial(MiniLLMHandler, runtime=runtime)
    server = ThreadingHTTPServer((args.host, args.port), handler)

    print("=" * 60)
    print("  🧠 MINI GPT — INTERACTIVE SERVER")
    print("=" * 60)
    if runtime.loaded:
        print(f"  ✅ Model loaded: {args.checkpoint} ({runtime.params:,} params on {runtime.device})")
    else:
        print(f"  ⚠️  Model not loaded: {runtime.error}")
    print(f"  🌐 Open: http://{args.host}:{args.port}")
    print("  Press Ctrl+C to stop.\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Server stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
