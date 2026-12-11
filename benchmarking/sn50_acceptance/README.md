# SN50 acceptance benchmarks

Scripts around the benchmarking Kit to produce an SN50 validation report (throughput per node
count, variation across repeats, scaling efficiency) for Qwen3-235B and Llama 3.1 405B on
SambaStack. The Kit itself is not modified: these scripts build the prompts, call the Kit's own
evaluator in custom mode, and turn its raw files into the report tables.

| File | What it does |
|---|---|
| `configs/qwen3_235b.yaml`, `configs/llama31_405b.yaml` | Workload, instance size, optional target, concurrency, repeats |
| `make_dataset.py` | Unique prompts of an exact token count (chat template included) |
| `run_point.py` | One point: N nodes, concurrency C, R repeats, each with a warm-up on separate prompts |
| `aggregate.py` | `requests.csv`, `runs.csv`, `points.csv`, Table 2 (and Table 1) in the report's format |
| `capture_env.sh` | Read-only snapshot of the cluster (nodes, ModelDeployments, images, helm, host CPU when the cluster publishes it). `kubernetes.io/arch=amd64` only means x86-64, so confirm the host CPU vendor with infra |
| `environment.yaml` | Table 1 values, filled by hand from the snapshot and the deployment owners |
| `tests/test_end_to_end.py` | Whole pipeline against a fake endpoint, no cluster needed |

## Setup

```bash
cd benchmarking
python3.11 -m venv .venv && source .venv/bin/activate
pip install uv && uv pip install -r requirements.txt
cd sn50_acceptance
python tests/test_end_to_end.py        # about 2 minutes; downloads the Qwen3 tokenizer once
```

Point the Kit at the SambaStack endpoint under test, as for any other Kit run:

```bash
export SAMBANOVA_API_BASE=https://<your-sambastack-api-host>/v1
export SAMBANOVA_API_KEY=<your key>
ulimit -n 4096
```

## Runbook

1. **Snapshot the cluster** and check the ModelDeployment has `ENABLE_IGNORE_EOS: "true"`
   (without it outputs stop before the requested length and every point gets flagged):
   ```bash
   ./capture_env.sh
   ```
2. **Smoke test** (one repeat, a few requests per worker):
   ```bash
   python run_point.py --config configs/qwen3_235b.yaml --nodes 2 --repeats 1 --requests-per-worker 3 --note "smoke"
   python aggregate.py ../data/sn50_acceptance/qwen3-235b
   ```
   Pass: no flags other than "only 1 repeat(s)"; in `report/requests.csv` every `output_tokens`
   is 512, `input_tokens` is about 16,000 and `cached_tokens` is 0.
3. **Find the knee** on one instance (1 repeat each), then pick the concurrency with the best
   throughput that does not queue badly (TTFT in `runs.csv`):
   ```bash
   for c in 8 12 16 24; do python run_point.py --config configs/qwen3_235b.yaml --nodes 2 --concurrency $c --repeats 1; done
   ```
4. **Measure each node count** with the chosen concurrency per instance. `concurrency_per_instance`
   in the config is the knee per instance (24 for Qwen3-235B at 16K/512) and is multiplied by the
   number of instances; `--concurrency` overrides it with a total for all instances:
   ```bash
   python run_point.py --config configs/qwen3_235b.yaml --nodes 2
   python run_point.py --config configs/qwen3_235b.yaml --nodes 4      # after scaling to 2 instances
   ```
   The node count is a deployment change (replicas), not a script flag: scale the deployment
   first, check all instances are Running, then run the point.
5. **Build the tables**:
   ```bash
   python aggregate.py ../data/sn50_acceptance/qwen3-235b --environment environment.yaml
   ```
   Output in `../data/sn50_acceptance/qwen3-235b/report/`. `--metric` picks what Table 2 shows:
   `steady_total` (default), `steady_output`, `whole_total`, `whole_output`.

For 405B use `configs/llama31_405b.yaml` (4 nodes per instance). Make sure the deployment's
context limit fits 4,000 input + 512 output tokens. With speculative decoding, `runs.csv` carries
the mean draft acceptance rate, which should be reported next to every 405B number.

`target_tokens_per_s` in a config is optional; when set, Table 2 shows the linear target per row.
Keep committed configs at `null` and put real targets in a copy named `configs/<name>.local.yaml`,
which git ignores; pass that copy with `--config`.

## Definitions

- **Throughput**: tokens over seconds, all requests together. `total` counts input + output,
  `output` counts output only. Both are reported.
- **Steady window**: from the first refill (start of request C+1) to the last moment all C
  workers were busy. Input tokens are spread over each request's prefill, output tokens over
  its decode. The whole-run figure is kept too.
- **Variation**: (max − min) / mean across repeats, reported as measured (not a flag).
- **Scaling efficiency**: mean at N nodes ÷ (N / base nodes × mean at base nodes).
- **Flags**: a point is clean only with zero errors, every output at the target length, inputs
  within 1% of the target, no cached prompt tokens, at least 3 repeats and a steady window covering at least half the run.

## What a run leaves on disk

```
../data/sn50_acceptance/<label>/<timestamp>_n<nodes>_c<concurrency>/
  manifest.json        plan, config, git commit, command line
  runs.jsonl           one line per measured repeat, pointing at the Kit's files
  datasets/            the exact prompts sent (warm-up and measured, per repeat)
  warmup/              Kit output for warm-up runs (not used in the tables)
  runs/                Kit output for measured runs (_summary.json, _individual_responses.json)
```
