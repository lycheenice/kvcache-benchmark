# Scripts

## load_test.py

Replay multi-turn SWE-bench agentic traces against an OpenAI-compatible endpoint with configurable concurrency. Measures KV cache hit rate and SLO metrics.

### Quick Start

```bash
source .venv/bin/activate

# Against local TensorRT-LLM endpoint (no auth)
python scripts/load_test.py \
  --dataset data/codex_swebenchpro_traces/codex_swebenchpro.json \
  --max-trials 2 --max-turns 3 --concurrency 1

# Against DeepSeek (API key from env)
export DEEPSEEK_API_KEY="sk-..."
python scripts/load_test.py \
  --dataset data/codex_swebenchpro_traces/codex_swebenchpro.json \
  --endpoint https://api.deepseek.com/v1 \
  --model deepseek-chat \
  --max-trials 5 --concurrency 4
```

### Concurrency Ramp

```bash
for c in 1 4 8 16 32; do
  python scripts/load_test.py \
    --concurrency $c --max-trials 20 --max-turns 5 \
    --output results_c${c}.json --save-content
done
```

### With Server-Side Cross-Validation

```bash
python scripts/load_test.py \
  --concurrency 8 --max-trials 20 \
  --prometheus http://106.75.235.215:8088/prometheus/metrics \
  --output results.json
```

Reports both client-side token-level cache rate and server-side block-level cache rate (delta from `trtllm_kv_cache_*` metrics).

### Key Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | (required) | JSON trace file |
| `--endpoint` | `http://106.75.235.215:8088/v1` | API base URL |
| `--model` | `GLM-5.1-FP8` | Model name |
| `--concurrency` | `4` | Max concurrent **trials** (not requests). Each trial holds its slot for all turns, preserving intra-trial cache locality. |
| `--max-trials` | all | Cap number of trials |
| `--max-turns` | all | Cap turns per trial |
| `--max-tokens` | `256` | Max output tokens per request. Increase for reasoning models (e.g. 2048) to see full responses. |
| `--timeout` | `300` | Per-request timeout (seconds) |
| `--api-key` | `$DEEPSEEK_API_KEY` or `$OPENAI_API_KEY` | Bearer token |
| `--prometheus` | none | Prometheus metrics URL for server-side block-level cross-validation |
| `--save-content` | off | Save full input messages + output text in results JSON |
| `--output` | none | Save results to JSON file |
| `--verbose` | off | Real-time per-request metrics to stderr |

### Output Metrics

**Client-side (token-level)** — from `usage.prompt_tokens_details.cached_tokens`:

- `cache_hit_rate`: `cached_tokens / prompt_tokens`
- Per-request percentiles (P50/P90/P99)
- Per-turn breakdown

**Server-side (block-level)** — from Prometheus `trtllm_kv_cache_*` delta snapshots:

- `block_hit_rate`: `Δreused / (Δreused + Δmissed)`
- Cache utilization (used/free/max blocks)
- Full vs partial block reuse

### Metric Alignment

Token-level hit rate (client) ≈ Block-level hit rate (server delta) when cache is not thrashing. Gap grows when:
- Many partial-block matches (single token change invalidates a 64-token block)
- Cache fragmentation under high concurrency
