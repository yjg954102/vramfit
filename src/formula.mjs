// VRAMFit core physics & memory formulas (zero dependencies, MIT)
// Synced with https://vram-fit.pages.dev/

export const MODELS = {
  qwen3_8b: {
    key: "qwen3_8b",
    slug: "qwen3-8b-vram",
    name: "Qwen 3 8B",
    total: 8.2,
    active: 8.2,
    layers: 36,
    kvHeads: 8,
    headDim: 128,
    attnType: "GQA",
    ggufBase: "Qwen3-8B",
    defaultQuant: "Q4_K_M",
    defaultCtx: 16384
  },
  qwen3_14b: {
    key: "qwen3_14b",
    slug: "qwen3-14b-vram",
    name: "Qwen 3 14B",
    total: 14.8,
    active: 14.8,
    layers: 40,
    kvHeads: 8,
    headDim: 128,
    attnType: "GQA",
    ggufBase: "Qwen3-14B",
    defaultQuant: "Q4_K_M",
    defaultCtx: 16384
  },
  mistral_small_24b: {
    key: "mistral_small_24b",
    slug: "mistral-small-24b-vram",
    name: "Mistral Small 3.1 24B",
    total: 24.0,
    active: 24.0,
    layers: 40,
    kvHeads: 8,
    headDim: 128,
    attnType: "GQA",
    ggufBase: "Mistral-Small-3.1-24B-Instruct-2503",
    defaultQuant: "Q4_K_M",
    defaultCtx: 16384
  },
  gemma3_27b: {
    key: "gemma3_27b",
    slug: "gemma3-27b-vram",
    name: "Gemma 3 27B",
    total: 27.4,
    active: 27.4,
    layers: 62,
    kvHeads: 16,
    headDim: 128,
    attnType: "GQA",
    ggufBase: "gemma-3-27b-it",
    defaultQuant: "Q4_K_M",
    defaultCtx: 16384
  },
  qwen3_32b: {
    key: "qwen3_32b",
    slug: "qwen3-32b-vram",
    name: "Qwen 3 32B",
    total: 32.8,
    active: 32.8,
    layers: 64,
    kvHeads: 8,
    headDim: 128,
    attnType: "GQA",
    ggufBase: "Qwen3-32B",
    defaultQuant: "Q4_K_M",
    defaultCtx: 16384
  },
  qwen3_30b_moe: {
    key: "qwen3_30b_moe",
    slug: "qwen3-30b-a3b-moe-vram",
    name: "Qwen 3 30B-A3B MoE",
    total: 30.5,
    active: 3.3,
    layers: 48,
    kvHeads: 4,
    headDim: 128,
    attnType: "GQA",
    sharedFrac: 0.14,
    ggufBase: "Qwen3-30B-A3B",
    defaultQuant: "Q4_K_M",
    defaultCtx: 32768
  },
  llama33_70b: {
    key: "llama33_70b",
    slug: "llama33-70b-vram",
    name: "Llama 3.3 70B",
    total: 70.6,
    active: 70.6,
    layers: 80,
    kvHeads: 8,
    headDim: 128,
    attnType: "GQA",
    ggufBase: "Llama-3.3-70B-Instruct",
    defaultQuant: "Q4_K_M",
    defaultCtx: 16384
  },
  gpt_oss_120b: {
    key: "gpt_oss_120b",
    slug: "gpt-oss-120b-vram",
    name: "gpt-oss-120b MoE",
    total: 116.8,
    active: 5.1,
    layers: 36,
    kvHeads: 8,
    headDim: 64,
    attnType: "GQA",
    sharedFrac: 0.08,
    ggufBase: "gpt-oss-120b",
    defaultQuant: "Q4_K_M",
    defaultCtx: 32768
  },
  qwen3_235b_moe: {
    key: "qwen3_235b_moe",
    slug: "qwen3-235b-a22b-moe-vram",
    name: "Qwen 3 235B-A22B MoE",
    total: 235.0,
    active: 22.0,
    layers: 94,
    kvHeads: 4,
    headDim: 128,
    attnType: "GQA",
    sharedFrac: 0.06,
    ggufBase: "Qwen3-235B-A22B",
    defaultQuant: "Q3_K_M",
    defaultCtx: 8192
  },
  deepseek_r1_671b: {
    key: "deepseek_r1_671b",
    slug: "deepseek-r1-671b-vram",
    name: "DeepSeek-R1 671B (MLA)",
    total: 671.0,
    active: 37.0,
    layers: 61,
    kvHeads: 1,
    headDim: 576,
    attnType: "MLA",
    mlaKvDim: 576,
    sharedFrac: 0.055,
    ggufBase: "DeepSeek-R1",
    defaultQuant: "Q4_K_M",
    defaultCtx: 16384
  }
};

export const QUANTS = {
  FP16: 16.0,
  Q8_0: 8.5,
  Q6_K: 6.56,
  Q5_K_M: 5.67,
  Q4_K_M: 4.85,
  IQ4_XS: 4.25,
  Q3_K_M: 3.89
};

export const KV_PRECISIONS = {
  f16: 2,
  fp16: 2,
  q8_0: 1,
  q4_0: 0.5
};

export const HARDWARE_PROFILES = [
  { id: "mac_mini_m4_16", name: "Mac mini M4 (16GB Unified)", usable: 12.0, bw: 120, eff: 0.78, tflops: 8.5, ppEff: 0.50, backend: "Metal" },
  { id: "rtx_5060ti_16", name: "RTX 5060 Ti 16GB", usable: 15.2, bw: 448, eff: 0.74, tflops: 94.9, ppEff: 0.36, backend: "CUDA" },
  { id: "rtx_5070ti_16", name: "RTX 5070 Ti 16GB", usable: 15.2, bw: 896, eff: 0.75, tflops: 175.8, ppEff: 0.36, backend: "CUDA" },
  { id: "mac_mini_m4pro_24", name: "Mac mini M4 Pro (24GB Unified)", usable: 18.0, bw: 273, eff: 0.78, tflops: 14.0, ppEff: 0.55, backend: "Metal" },
  { id: "rtx_3090_24_used", name: "RTX 3090 24GB (Used reference)", usable: 23.0, bw: 936, eff: 0.74, tflops: 142.0, ppEff: 0.35, backend: "CUDA" },
  { id: "rx_7900xtx_24", name: "RX 7900 XTX 24GB", usable: 23.0, bw: 960, eff: 0.68, tflops: 122.8, ppEff: 0.32, backend: "Vulkan/ROCm" },
  { id: "mac_studio_m4max_36", name: "Mac Studio M4 Max (36GB Unified)", usable: 27.0, bw: 410, eff: 0.78, tflops: 27.0, ppEff: 0.55, backend: "Metal" },
  { id: "rtx_5090_32", name: "RTX 5090 32GB", usable: 31.0, bw: 1792, eff: 0.75, tflops: 419.0, ppEff: 0.36, backend: "CUDA" },
  { id: "strix_halo_128", name: "Ryzen AI Max+ 395 (128GB Unified)", usable: 96.0, bw: 256, eff: 0.74, tflops: 59.0, ppEff: 0.42, backend: "Vulkan/ROCm" }
];

export function computeVram(arch, totalB, activeB, bpw, ctx, kvBytesPerElem, opts = {}) {
  const slots = Math.max(1, parseInt(opts.slots || 1, 10));
  const isMoe = activeB < totalB * 0.9;
  const moeOffload = Boolean(opts.moeOffload && isMoe);

  const effActive = Math.min(activeB, totalB);
  const weightsGB = ((totalB * bpw) / 8) * 1.03;
  const activeWeightsGB = ((effActive * bpw) / 8) * 1.03;

  // DeepSeek MLA compresses each layer's KV cache to 576 latent dims (kv_lora_rank=512 + qk_rope_head_dim=64)
  const isMla = Boolean(arch && arch.attnType === "MLA");
  const kvBytesPerTok = isMla
    ? arch.layers * (arch.mlaKvDim || 576) * kvBytesPerElem
    : 2 * arch.layers * arch.kvHeads * arch.headDim * kvBytesPerElem;

  const kvGB = (kvBytesPerTok * ctx * slots) / 1e9;
  const overheadGB = Math.min(2.2, 0.7 + totalB * 0.012);
  const totalGB = weightsGB + kvGB + overheadGB;

  const sharedFrac = isMoe ? (arch && arch.sharedFrac ? arch.sharedFrac : 0.1) : 1.0;
  const gpuWeightsGB = moeOffload ? weightsGB * sharedFrac : weightsGB;
  const hostRamGB = moeOffload ? weightsGB * (1 - sharedFrac) : 0;
  const gpuVramGB = gpuWeightsGB + kvGB + overheadGB;

  return {
    weightsGB,
    activeWeightsGB,
    kvGB,
    overheadGB,
    totalGB,
    gpuWeightsGB,
    gpuVramGB,
    hostRamGB,
    kvBytesPerTok,
    slots,
    isMla,
    isMoe,
    moeOffload
  };
}

export function estDecode(hw, activeWeightsGB, kvGB, opts = {}) {
  if (opts.moeOffload) {
    // Routed experts (~85% of active weights) stream from dual-channel host DDR5 (~75 GB/s effective)
    const ddr5Time = (activeWeightsGB * 0.85) / 75;
    const vramTime = (activeWeightsGB * 0.15 + kvGB * 0.25) / (hw.bw * hw.eff);
    return Math.max(1, Math.round(1 / (ddr5Time + vramTime)));
  }
  return Math.max(2, Math.round((hw.bw * hw.eff) / (activeWeightsGB + kvGB * 0.25)));
}

export function estPrefill(hw, activeB, opts = {}) {
  if (!hw || !hw.tflops) return 0;
  const base = (hw.tflops * 1000 * (hw.ppEff || 0.35)) / (2 * Math.max(1, activeB));
  const val = opts.moeOffload
    ? Math.min(base * 0.22, Math.max(25, 1800 / Math.max(2, activeB)))
    : base;
  return Math.max(5, Math.round(val));
}

export function formatTtft(ctx, ppTokSec) {
  if (!ppTokSec || ppTokSec <= 0) return "N/A";
  const sec = ctx / ppTokSec;
  if (sec < 10) return `~${sec.toFixed(1)}s`;
  if (sec < 120) return `~${Math.round(sec)}s`;
  return `~${(sec / 60).toFixed(1)}m`;
}

export function buildLlamaCommand(model, quantName, ctx, kvName, opts = {}) {
  const slots = Math.max(1, parseInt(opts.slots || 1, 10));
  const gguf = `${model.ggufBase}-${quantName}.gguf`;
  const kvFlag = kvName === "f16" || kvName === "fp16" ? "" : ` -ctk ${kvName} -ctv ${kvName}`;
  const slotFlag = slots > 1 ? ` -np ${slots}` : "";
  const otFlag = opts.moeOffload ? ' -ot ".ffn_.*_exps.=CPU"' : "";
  return `llama-server -m ${gguf} -ngl 99 -fa -c ${ctx}${kvFlag}${slotFlag}${otFlag}`;
}
