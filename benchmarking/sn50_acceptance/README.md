# SN50 acceptance benchmarks

Scripts around the benchmarking Kit to produce an SN50 validation report (throughput per node
count, variation across repeats, scaling efficiency) for Qwen3-235B and Llama 3.1 405B on
SambaStack. The Kit itself is not modified: these scripts build the prompts, call the Kit's own
evaluator in custom mode, and turn its raw files into the report tables.

| File | What it does |
|---|---|
| `configs/qwen3_235b.yaml`, `configs/llama31_405b.yaml` | Workload, instance size, optional target, concurrency, repeats |
| `make_dataset.py` | Unique prompts of an exact token count (chat template included), optionally in several processes |
| `run_point.py` | One point: N nodes, concurrency C, R repeats, each with a warm-up on separate prompts. With `--deployment` it first checks the deployment runs on exactly N nodes, and again at the end |
| `run_campaign.py` | A whole scaling campaign from a plan: racks drawn at random per point, deploy, check, snapshot, measure, report, tear down; resumable |
| `cluster.py` | kubectl helpers: rank pods of a ModelDeployment, their nodes, readiness |
| `campaigns/example.yaml` | Example campaign plan; real plans go in `campaigns/<name>.local.yaml` (ignored by git) |
| `aggregate.py` | `requests.csv`, `runs.csv`, `points.csv`, Table 2 (and Table 1) in the report's format |
| `capture_env.sh` | Read-only snapshot of the cluster (nodes, ModelDeployments, images, helm, host CPU when the cluster publishes it). `kubernetes.io/arch=amd64` only means x86-64, so confirm the host CPU vendor with infra |
| `environment.yaml` | Table 1 values, filled by hand from the snapshot and the deployment owners |
| `tests/test_end_to_end.py` | Whole pipeline against a fake endpoint, no cluster needed |
| `tests/test_campaign.py` | `run_campaign.py` end to end with a fake kubectl and a fake endpoint |
| `tests/smoke_concurrency.py` | One point at 384 concurrent 16K-token requests against the fake endpoint: does the client keep up |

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

## Scaling campaign (phase 2)

`run_campaign.py` runs every rack count of one model in a row, unattended. Each point:

1. draws its racks at random from the inventory (seeded, independently of the other points);
2. deploys `instances = racks x nodes_per_rack / nodes_per_instance` instances on them;
3. waits until the deployment serves, then checks that exactly the expected rank pods are ready,
   one per node, all on the drawn nodes;
4. snapshots the cluster into the point's folder (`capture_env.sh`);
5. runs `run_point.py` (which checks the placement again at the end) and refreshes the report;
6. tears the deployment down.

Prompts for the next point are built in the background while the current one runs, and deleted
after use (a 16-rack Qwen point needs ~21,000 prompts of 16K tokens, about 1.5 GB).

```bash
python run_campaign.py inventory                          # node names, hosts, rack labels
python run_campaign.py plan   campaigns/<name>.local.yaml # points, racks drawn, prompt count
python run_campaign.py run    campaigns/<name>.local.yaml # Ctrl-C safe; run again to resume
python run_campaign.py status campaigns/<name>.local.yaml # one line per point: mean, % of target, scaling
```

The inventory is `racks:` in the plan (rack -> its nodes), or `rack_label` when a node label
names the rack. With `racks_by: host` the lists hold host names, as a datacenter inventory gives
them, and are matched to nodes through the nodes' host label when the campaign runs.

Deploy modes (`deploy.mode` in the plan): `manual` pauses at each point, says what to deploy and
waits for Enter, then does the checks itself; `kubectl` applies a ModelDeployment with
`groups[].minReplicas` set per point and a `nodeSelector` on a temporary node label
(`sn50-acceptance/pool=<point>`) that it sets on the drawn racks and removes afterwards. The
selector goes on each group and replaces the operator's default one, so the template's
`nodeSelector` must carry the arch label your cluster uses; it is merged in. Before
starting, the campaign refuses to run if another deployment serves the same model, since the
gateway could send it part of the load.

Two more checks, both optional:

- `deploy.forbidden_env` in the plan lists environment variables that must not be set in the
  serving pods (profiling or debug switches). A point is not measured if one is found.
- `acceptance_probe_requests_per_worker` in the model config adds a short run in the Kit's
  debugging mode after the repeats, on its own prompts, to read the draft acceptance rate of a
  speculative-decoding model. It is stored in the manifest and shown in `runs.csv`
  (`acceptance_rate_source: probe`); it never enters the throughput numbers.

Before a campaign, check that the gateway's rate limits and queue depth for the tier you use are
above what the largest point sends (its concurrency in flight, and requests per minute of about
concurrency x 60 / seconds per request). Default tiers are usually far below that.

Everything lands in `../data/sn50_acceptance/campaigns/<name>/`: `state.json` (status of every
point, racks drawn, placement), `campaign.log`, `points/<id>/` (snapshot and run_point output)
and `report/` (Table 2 across all points).

Run it from a host that stays up for the whole campaign (about 14 hours for both models),
ideally close to the cluster, inside `tmux` or `screen`.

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

`manifest.json` also records the placement before and after the run when `--deployment` is given.


```
../data/sn50_acceptance/<label>/<timestamp>_n<nodes>_c<concurrency>/
  manifest.json        plan, config, git commit, command line
  runs.jsonl           one line per measured repeat, pointing at the Kit's files
  datasets/            the exact prompts sent (warm-up and measured, per repeat)
  warmup/              Kit output for warm-up runs (not used in the tables)
  runs/                Kit output for measured runs (_summary.json, _individual_responses.json)
```
