#!/usr/bin/env node
import {
  MODELS,
  QUANTS,
  KV_PRECISIONS,
  HARDWARE_PROFILES,
  computeVram,
  estDecode,
  estPrefill,
  formatTtft,
  buildLlamaCommand
} from "../src/formula.mjs";

function printHelp() {
  console.log(`vramfit - Local LLM VRAM, GQA/MLA KV Cache, -np & -ot Offload Calculator

Usage:
  vramfit [options]

Options:
  --model <key>    Model preset (default: qwen3_32b). Use --list to see all presets.
  --quant <name>   Weight quant: FP16, Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M
  --ctx <tokens>   Context length per slot (default: model default, e.g. 16384)
  --kv <type>      KV cache precision: f16, q8_0 (default), q4_0
  --np <slots>     Parallel llama-server slots (default: 1)
  --ot             Enable hybrid MoE CPU offload (-ot ".ffn_.*_exps.=CPU")
  --json           Output JSON instead of formatted tables
  --list           List all built-in model presets
  -h, --help       Show this help

Examples:
  vramfit --model qwen3_32b --quant Q4_K_M --ctx 16384 --kv q8_0
  vramfit --model qwen3_32b --quant Q4_K_M --ctx 32768 --np 2
  vramfit --model gpt_oss_120b --quant Q4_K_M --ctx 32768 --ot
  vramfit --model deepseek_r1_671b --quant Q4_K_M --ctx 16384 --ot

Interactive web UI: https://vram-fit.pages.dev/`);
}

function parseArgs(argv) {
  const args = { model: "qwen3_32b", kv: "q8_0", np: 1, ot: false, json: false, list: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") args.help = true;
    else if (a === "--list") args.list = true;
    else if (a === "--json") args.json = true;
    else if (a === "--ot") args.ot = true;
    else if (a === "--model" && argv[i + 1]) args.model = argv[++i];
    else if (a === "--quant" && argv[i + 1]) args.quant = argv[++i].toUpperCase();
    else if (a === "--ctx" && argv[i + 1]) args.ctx = parseInt(argv[++i], 10);
    else if (a === "--kv" && argv[i + 1]) args.kv = argv[++i].toLowerCase();
    else if (a === "--np" && argv[i + 1]) args.np = parseInt(argv[++i], 10);
  }
  return args;
}

const args = parseArgs(process.argv.slice(2));
if (args.help) {
  printHelp();
  process.exit(0);
}

if (args.list) {
  console.log("Built-in model presets:\n");
  for (const m of Object.values(MODELS)) {
    const kind = m.active < m.total * 0.9 ? `MoE (${m.active}B active)` : "Dense";
    console.log(`  ${m.key.padEnd(20)} ${m.name.padEnd(26)} ${String(m.total + "B").padEnd(8)} ${kind.padEnd(18)} ${m.attnType}`);
  }
  process.exit(0);
}

const model = MODELS[args.model];
if (!model) {
  console.error(`Unknown model preset: ${args.model}\nRun 'vramfit --list' to see valid presets.`);
  process.exit(1);
}

const quantName = args.quant || model.defaultQuant;
const bpw = QUANTS[quantName];
if (!bpw) {
  console.error(`Unknown quant: ${quantName}\nValid quants: ${Object.keys(QUANTS).join(", ")}`);
  process.exit(1);
}

const kvBytes = KV_PRECISIONS[args.kv];
if (!kvBytes) {
  console.error(`Unknown KV precision: ${args.kv}\nValid values: f16, q8_0, q4_0`);
  process.exit(1);
}

const ctx = Number.isFinite(args.ctx) && args.ctx > 0 ? args.ctx : model.defaultCtx;
const slots = Number.isFinite(args.np) && args.np > 0 ? args.np : 1;

const res = computeVram(model, model.total, model.active, bpw, ctx, kvBytes, {
  slots,
  moeOffload: args.ot
});

const cmd = buildLlamaCommand(model, quantName, ctx, args.kv, {
  slots,
  moeOffload: res.moeOffload
});

const hardware = HARDWARE_PROFILES.map((hw) => {
  const fits = hw.usable >= res.gpuVramGB;
  const decode = estDecode(hw, res.activeWeightsGB, res.kvGB, { moeOffload: res.moeOffload });
  const prefill = estPrefill(hw, model.active, { moeOffload: res.moeOffload });
  const ttft = formatTtft(ctx, prefill);
  return {
    name: hw.name,
    backend: hw.backend,
    usableGB: hw.usable,
    fits,
    headroomGB: +(hw.usable - res.gpuVramGB).toFixed(1),
    estDecodeTokSec: decode,
    estPrefillTokSec: prefill,
    estTtft: ttft
  };
});

if (args.json) {
  console.log(JSON.stringify({ model: model.key, quant: quantName, ctx, kv: args.kv, slots, result: res, command: cmd, hardware }, null, 2));
  process.exit(0);
}

console.log(`\nVRAMFit | ${model.name} | ${quantName} (${bpw} bpw) | ${ctx.toLocaleString()} ctx | ${args.kv.toUpperCase()} KV | -np ${slots}${res.moeOffload ? " | -ot CPU MoE offload" : ""}`);
console.log("-".repeat(92));
console.log(`Total footprint : ${res.totalGB.toFixed(2)} GB (Est. +-5-10% runtime variance)`);
console.log(`  Weights       : ${res.weightsGB.toFixed(2)} GB${res.moeOffload ? ` (GPU shared: ${res.gpuWeightsGB.toFixed(2)} GB | Host DDR5 experts: ${res.hostRamGB.toFixed(1)} GB)` : ""}`);
console.log(`  KV cache      : ${res.kvGB.toFixed(2)} GB (${res.isMla ? "MLA 576-dim compressed" : "GQA"}, ${res.kvBytesPerTok.toLocaleString()} B/tok x ${slots} slot${slots > 1 ? "s" : ""})`);
console.log(`  Runtime       : ${res.overheadGB.toFixed(2)} GB`);
if (res.moeOffload) {
  console.log(`GPU VRAM target : ${res.gpuVramGB.toFixed(2)} GB  |  Recommended host RAM: >= ${Math.ceil(res.hostRamGB + 16)} GB DDR5`);
}
console.log(`\nRun command:\n  ${cmd}\n`);

console.log("Hardware".padEnd(36) + "Usable".padEnd(10) + "Status".padEnd(15) + "Decode(tg)*".padEnd(14) + "Prefill(pp)* (TTFT)");
console.log("-".repeat(95));
for (const h of hardware) {
  const status = h.fits ? `FIT (+${h.headroomGB}G)` : "OOM";
  const dec = h.fits ? `~${h.estDecodeTokSec} tok/s` : "-";
  const pp = h.fits ? `~${h.estPrefillTokSec} t/s (${h.estTtft})` : "-";
  console.log(h.name.padEnd(36) + `${h.usableGB} GB`.padEnd(10) + status.padEnd(15) + dec.padEnd(14) + pp);
}
console.log("\n*Physics estimates (+-15-25%), not lab benchmarks. Interactive matcher: https://vram-fit.pages.dev/\n");
