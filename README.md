# VRAMFit

Open-source CLI and physics formulas for sizing local LLMs on consumer GPUs and unified memory workstations.

Live interactive web calculator: **[https://vram-fit.pages.dev/](https://vram-fit.pages.dev/)**

Most VRAM calculators only multiply parameter count by bits per weight. That breaks quickly in real `llama.cpp` / `llama-server` setups:
- **DeepSeek MLA vs GQA KV cache:** DeepSeek-R1 671B compresses KV cache to 576 latent dims per layer (~0.58 GB at 16K Q8_0 KV instead of 10+ GB under naive GQA formulas).
- **Parallel slots (`-np`):** Coding agents and local team servers running `-np 2` or `-np 4` multiply KV cache allocation linearly while sharing weights.
- **Hybrid MoE CPU+GPU offload (`-ot ".ffn_.*_exps.=CPU"`):** Sparse MoE checkpoints like `gpt-oss-120b` or `DeepSeek-R1` keep shared attention + KV cache in 12-32 GB GPU VRAM while streaming routed experts from host DDR5.
- **Prompt prefill (`pp512`) vs decode (`tg128`):** Unified memory machines often show respectable decode speeds in chat while stalling 5-10x longer than CUDA GPUs on 32K coding agent prompt ingestion.

## Quick Start (Zero Dependencies, Node 18+)

```bash
git clone https://github.com/yjg954102/vramfit.git
cd vramfit

# Default: Qwen 3 32B Q4_K_M @ 16K ctx, Q8_0 KV
node bin/vramfit.mjs

# Coding agent setup: 32K context with 2 parallel slots (-np 2)
node bin/vramfit.mjs --model qwen3_32b --quant Q4_K_M --ctx 32768 --kv q8_0 --np 2

# Hybrid MoE offload: gpt-oss-120b on a 16 GB GPU + 64-96 GB DDR5
node bin/vramfit.mjs --model gpt_oss_120b --quant Q4_K_M --ctx 32768 --ot

# DeepSeek-R1 671B with true 576-dim MLA KV cache
node bin/vramfit.mjs --model deepseek_r1_671b --quant Q4_K_M --ctx 16384 --ot

# List all 10 built-in presets or emit machine-readable JSON
node bin/vramfit.mjs --list
node bin/vramfit.mjs --model mistral_small_24b --json
```

Run the unit tests:

```bash
npm test
```

## Formulas

### 1. Weight Footprint

```text
weights_GB = (total_params_B * bpw / 8) * 1.03
```

The 1.03 factor accounts for GGUF tensor metadata, quantization scales, and block alignment padding.

### 2. KV Cache (GQA vs DeepSeek MLA, with `-np` slots)

For standard Grouped Query Attention (GQA):

```text
kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * kv_bytes_per_elem
```

For DeepSeek Multi-head Latent Attention (MLA):

```text
kv_bytes_per_token = num_layers * (kv_lora_rank + qk_rope_head_dim) * kv_bytes_per_elem
                   = 61 * (512 + 64) * kv_bytes_per_elem
```

Total KV cache across parallel slots (`-np`):

```text
kv_GB = (kv_bytes_per_token * context_tokens * slots) / 1e9
```

### 3. Hybrid MoE CPU Offload (`-ot ".ffn_.*_exps.=CPU"`)

```text
gpu_weights_GB = weights_GB * shared_fraction
host_ram_GB    = weights_GB * (1 - shared_fraction)
gpu_vram_GB    = gpu_weights_GB + kv_GB + runtime_overhead_GB
```

### 4. Throughput Physics Estimates

- **Decode (`tg128`, memory-bandwidth bound):** `(effective_bandwidth_GBs) / (active_weights_GB + 0.25 * kv_GB)` (with DDR5 streaming term when `-ot` is active).
- **Prompt prefill (`pp512`, compute bound):** `(fp16_TFLOPS * 1000 * compute_eff) / (2 * active_params_B)`.

Expect roughly `+-5-10%` variance on VRAM across runtimes (`llama.cpp`, MLX, vLLM) and `+-15-25%` variance on throughput estimates compared to real hardware benchmarks.

## Built-in Presets (Q4_K_M, Q8_0 KV, `-np 1`)

| Model | Params (Active) | Attention | Default Ctx | Full Footprint | Interactive Web Breakdown |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen 3 8B | 8.2B (8.2B) | GQA (36L, 8 KV) | 16K | ~7.1 GB | [Qwen 3 8B VRAM](https://vram-fit.pages.dev/models/qwen3-8b-vram) |
| Qwen 3 14B | 14.8B (14.8B) | GQA (40L, 8 KV) | 16K | ~11.5 GB | [Qwen 3 14B VRAM](https://vram-fit.pages.dev/models/qwen3-14b-vram) |
| Mistral Small 3.1 24B | 24.0B (24.0B) | GQA (40L, 8 KV) | 16K | ~17.3 GB | [Mistral Small 24B VRAM](https://vram-fit.pages.dev/models/mistral-small-24b-vram) |
| Gemma 3 27B | 27.4B (27.4B) | GQA (62L, 16 KV) | 16K | ~22.3 GB | [Gemma 3 27B VRAM](https://vram-fit.pages.dev/models/gemma3-27b-vram) |
| Qwen 3 32B | 32.8B (32.8B) | GQA (64L, 8 KV) | 16K | ~23.7 GB | [Qwen 3 32B VRAM](https://vram-fit.pages.dev/models/qwen3-32b-vram) |
| Qwen 3 30B-A3B MoE | 30.5B (3.3B) | GQA (48L, 4 KV) | 32K | ~21.7 GB (~5.3 GB GPU w/ `-ot`) | [Qwen 3 30B-A3B VRAM](https://vram-fit.pages.dev/models/qwen3-30b-a3b-moe-vram) |
| Llama 3.3 70B | 70.6B (70.6B) | GQA (80L, 8 KV) | 16K | ~48.3 GB | [Llama 3.3 70B VRAM](https://vram-fit.pages.dev/models/llama33-70b-vram) |
| gpt-oss-120b MoE | 116.8B (5.1B) | GQA (36L, 8 KV) | 32K | ~76.2 GB (~9.1 GB GPU w/ `-ot`) | [gpt-oss-120b VRAM](https://vram-fit.pages.dev/models/gpt-oss-120b-vram) |
| Qwen 3 235B-A22B MoE | 235B (22B) | GQA (94L, 4 KV) | 8K | ~120.7 GB (Q3_K_M, ~10.1 GB GPU w/ `-ot`) | [Qwen 3 235B VRAM](https://vram-fit.pages.dev/models/qwen3-235b-a22b-moe-vram) |
| DeepSeek-R1 671B | 671B (37B) | MLA (61L, 576d) | 16K | ~421.8 GB (~25.8 GB GPU w/ `-ot`) | [DeepSeek-R1 671B VRAM](https://vram-fit.pages.dev/models/deepseek-r1-671b-vram) |

## Technical Field Guides

- [Used RTX 3090 24GB vs New RTX 5060 Ti 16GB and RTX 5090 32GB](https://vram-fit.pages.dev/guides/used-rtx-3090-vs-rtx-5060-ti-5090)
- [Apple Silicon Unified Memory: The 32K Prompt Prefill Reality](https://vram-fit.pages.dev/guides/mac-unified-memory-prefill-bottleneck)
- [Local LLM Hardware for Coding Agents (32K-64K Context and `-np 2`)](https://vram-fit.pages.dev/guides/coding-agent-local-llm-rig)
- [Running 120B-671B MoE Models via Hybrid CPU+GPU Offload (`-ot`)](https://vram-fit.pages.dev/guides/moe-cpu-gpu-hybrid-offload)

## Transparency

This CLI repository is pure MIT-licensed math with zero tracking and zero affiliate links. The companion web calculator at `vram-fit.pages.dev` uses optional Amazon affiliate links on hardware that fits the calculated VRAM target (and zero buy links on OOM hardware) to keep hosting free.

## License

MIT
