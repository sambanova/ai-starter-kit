# SambaNova: publish each served model's facts in its /models listing

- Upstream spec: SambaNova cloud API — public OpenAPI at
  `sambanova/sambanova-inference-api-spec` (`GET /models` already returns
  `context_length` and `max_completion_tokens` per model); starter kit
  `sambanova/ai-starter-kit`.
- Deliverables: `client/check.ts` (reference client, bun/node) and `server/`
  (a listing item whose `describedby` carries a model-layer facts document in
  the published shape, contract H4; fixture limits are illustrative).
- Integration point (host side): the `/models` response builder — one
  descriptor per item from the route's own facts (H1-H5); client precedence
  is C4.
- Verification: `bun client/check.ts server/listing.json Meta-Llama-3.3-70B-Instruct`
  prints `{"model":"Meta-Llama-3.3-70B-Instruct","layer":"model","context":131072,"output":8192}`
  with digest and size verified.
