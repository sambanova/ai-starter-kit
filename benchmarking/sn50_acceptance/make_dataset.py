"""Builds a JSONL dataset of unique prompts, each exactly N tokens long, for the Kit's custom mode.

Why not the Kit's synthetic mode: it sends the same prompt on every request, so any prefix cache
on the server would flatter the numbers. Here every prompt starts with its own id, so no two
requests (and no two repeats) share a prefix.

Token count: by default the count includes the chat template the server wraps around the user
message (`--count-mode chat`), so the server's `prompt_tokens` should come out at the target. The
aggregation script checks the server's figure on every request anyway.

Usage:
    python make_dataset.py --tokenizer Qwen/Qwen3-235B-A22B-Instruct-2507 \
        --num-prompts 160 --input-tokens 16000 --nonce qwen-r1 --output ./qwen_16k.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
KIT_PROMPTS = os.path.join(HERE, '..', 'prompts', 'user-prompt_template-text_instruct.yaml')

TASK = (
    'Task: using the notes above only as loose background, write a detailed, well structured essay '
    'on the history and future of computing hardware. Keep writing until you are stopped.'
)


def load_tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)  # type: ignore[no-untyped-call]


def _sentences() -> List[str]:
    """Background text: the Kit's own prompt templates, split into sentences."""
    with open(KIT_PROMPTS) as fh:
        data = yaml.safe_load(fh)
    texts = [p['template'] for p in data['multiple_prompts']] + [p['template'] for p in data['default_prompt']]
    out: List[str] = []
    for t in texts:
        for s in ' '.join(t.split()).replace('?', '.').split('.'):
            s = s.strip()
            if len(s) > 20:
                out.append(s + '.')
    return out


class PromptBuilder:
    def __init__(self, tokenizer: Any, count_mode: str = 'chat') -> None:
        if count_mode not in ('chat', 'raw'):
            raise ValueError("count_mode must be 'chat' or 'raw'")
        self.tok = tokenizer
        self.count_mode = count_mode
        if count_mode == 'chat' and not getattr(tokenizer, 'chat_template', None):
            raise ValueError(f'Tokenizer {tokenizer.name_or_path} has no chat template; use --count-mode raw')
        self.sentences = _sentences()

    def count(self, text: str) -> int:
        if self.count_mode == 'chat':
            ids = self.tok.apply_chat_template(
                [{'role': 'user', 'content': text}], add_generation_prompt=True, tokenize=True
            )
            return len(ids)
        return len(self.tok.encode(text, add_special_tokens=False))

    def _assemble(self, header: str, filler: str) -> str:
        return f'{header}\n\nNotes:\n{filler}\n\n{TASK}'

    def build(self, target: int, header: str, rng: random.Random) -> str:
        overhead = self.count(self._assemble(header, ''))
        if target <= overhead:
            raise ValueError(f'Target {target} tokens is smaller than the fixed part ({overhead} tokens)')

        # Shuffled background text, grown until the tokenizer says it covers the target with margin,
        # then cut to size by tokens.
        needed = target - overhead + 64
        pieces: List[str] = []
        filler_ids: List[int] = []
        while len(filler_ids) < needed:
            words = 0
            while words < (needed - len(filler_ids)) + 50:
                s = rng.choice(self.sentences)
                pieces.append(s)
                words += len(s.split())
            filler_ids = self.tok.encode(' '.join(pieces), add_special_tokens=False)

        # Cutting token ids mid-word makes the count jump by one either way, so cut a little short
        # at a word boundary, then top up one ' the' (one token) at a time to land exactly.
        k = max(1, target - overhead - 8)
        filler = self.tok.decode(filler_ids[:k]).rsplit(' ', 1)[0]
        for _ in range(64):
            n = self.count(self._assemble(header, filler))
            if n == target:
                return self._assemble(header, filler)
            if n > target:
                break
            filler += ' the'
        raise RuntimeError(f'Could not build a prompt of exactly {target} tokens')


def make_dataset(
    builder: PromptBuilder,
    num_prompts: int,
    input_tokens: int,
    nonce: str,
    output_path: str,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    rng = random.Random(seed if seed is not None else nonce)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    counts = []
    with open(output_path, 'w') as fh:
        for i in range(num_prompts):
            header = f'Request {nonce}-{i:05d}.'
            text = builder.build(input_tokens, header, rng)
            counts.append(builder.count(text))
            fh.write(json.dumps({'prompt': text}) + '\n')
    return {
        'path': output_path,
        'num_prompts': num_prompts,
        'input_tokens_target': input_tokens,
        'count_mode': builder.count_mode,
        'tokenizer': builder.tok.name_or_path,
        'min_tokens': min(counts),
        'max_tokens': max(counts),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        '--tokenizer', required=True, help='HuggingFace tokenizer id, e.g. Qwen/Qwen3-235B-A22B-Instruct-2507'
    )
    p.add_argument('--num-prompts', type=int, required=True)
    p.add_argument('--input-tokens', type=int, required=True)
    p.add_argument('--nonce', required=True, help='Unique tag written at the start of every prompt')
    p.add_argument('--output', required=True)
    p.add_argument('--count-mode', choices=['chat', 'raw'], default='chat')
    args = p.parse_args()

    builder = PromptBuilder(load_tokenizer(args.tokenizer), args.count_mode)
    info = make_dataset(builder, args.num_prompts, args.input_tokens, args.nonce, args.output)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
