"""A tiny OpenAI-compatible streaming endpoint for testing the harness without a cluster.

It serves POST /v1/chat/completions with `stream: true`, holds at most `batch` requests at once
(the rest queue), spends a prefill time proportional to the prompt, then streams `max_tokens`
tokens and a final usage chunk shaped like SambaStack's (prompt_tokens, completion_tokens,
time_to_first_token, ...). Prompt tokens are counted with the same tokenizer and chat template
as the harness, so the input check is exercised for real.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable


def make_server(
    port: int,
    count_prompt: Callable[[str], int],
    batch: int = 4,
    prefill_tok_per_s: float = 200_000.0,
    decode_tok_per_s: float = 2_000.0,
    chunk_tokens: int = 8,
    stop_early_every: int = 0,
    fail_every: int = 0,
) -> ThreadingHTTPServer:
    slots = threading.Semaphore(batch)
    counter = {'n': 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep test output quiet
            pass

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with lock:
                counter['n'] += 1
                n = counter['n']
            if fail_every and n % fail_every == 0:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error": "injected failure"}')
                return
            prompt = body['messages'][0]['content']
            max_tokens = int(body.get('max_tokens', 16))
            if stop_early_every and n % stop_early_every == 0:
                max_tokens = max_tokens // 2
            prompt_tokens = count_prompt(prompt)

            t0 = time.monotonic()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            with slots:
                time.sleep(prompt_tokens / prefill_tok_per_s)
                ttft = time.monotonic() - t0
                sent = 0
                decode_start = time.monotonic()
                while sent < max_tokens:
                    k = min(chunk_tokens, max_tokens - sent)
                    time.sleep(k / decode_tok_per_s)
                    chunk = {'choices': [{'index': 0, 'delta': {'content': ' tok' * k}}]}
                    self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode())
                    self.wfile.flush()
                    sent += k
                decode_s = time.monotonic() - decode_start
            usage = {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': sent,
                'total_tokens': prompt_tokens + sent,
                'time_to_first_token': ttft,
                'total_latency': time.monotonic() - t0,
                'completion_tokens_after_first_per_sec': (sent - 1) / decode_s if decode_s else None,
            }
            # Like the real server: the acceptance rate only comes back in debugging mode.
            if 'accuracy_debug' in (self.headers.get('ss-sn-options') or ''):
                usage['acceptance_rate'] = 0.7
            final = {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}], 'usage': usage}
            self.wfile.write(f'data: {json.dumps(final)}\n\n'.encode())
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()

    class Server(ThreadingHTTPServer):
        # Python's default listen backlog is 5: at hundreds of simultaneous connects the kernel drops
        # SYNs and clients end in ConnectTimeout. Real gateways queue far more.
        request_queue_size = 4096
        daemon_threads = True

    return Server(('127.0.0.1', port), Handler)


def serve_in_background(server: ThreadingHTTPServer) -> threading.Thread:
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return t


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--tokenizer', default='Qwen/Qwen3-235B-A22B-Instruct-2507')
    a = p.parse_args()
    from transformers import AutoTokenizer

    tok: Any = AutoTokenizer.from_pretrained(a.tokenizer)  # type: ignore[no-untyped-call]

    def count(text: str) -> int:
        return len(
            tok.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True, tokenize=True)
        )

    print(f'Fake endpoint on http://127.0.0.1:{a.port}/v1 (batch {a.batch})')
    make_server(a.port, count, batch=a.batch).serve_forever()
