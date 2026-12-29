import test from "node:test";
import assert from "node:assert/strict";
import {
  MODELS,
  QUANTS,
  KV_PRECISIONS,
  HARDWARE_PROFILES,
  computeVram,
  estDecode,
  estPrefill,
  buildLlamaCommand
} from "../src/formula.mjs";

test("Qwen 3 32B Q4_K_M 16K Q8_0 KV exceeds 23 GB usable 24GB GPU budget", () => {
  const m = MODELS.qwen3_32b;
  const r = computeVram(m, m.total, m.active, QUANTS.Q4_K_M, 16384, KV_PRECISIONS.q8_0);
  assert.ok(r.totalGB > 23.0 && r.totalGB < 24.5, `Expected ~23.7 GB, got ${r.totalGB}`);
  assert.ok(r.kvGB > 2.0 && r.kvGB < 2.3, `Expected ~2.15 GB KV, got ${r.kvGB}`);
});

test("DeepSeek-R1 671B uses compressed 576-dim MLA KV cache (~0.58 GB at 16K Q8_0)", () => {
  const m = MODELS.deepseek_r1_671b;
  const r = computeVram(m, m.total, m.active, QUANTS.Q4_K_M, 16384, KV_PRECISIONS.q8_0, { moeOffload: true });
  assert.equal(r.isMla, true);
  assert.equal(r.kvBytesPerTok, 61 * 576 * 1);
  assert.ok(r.kvGB > 0.5 && r.kvGB < 0.65, `Expected ~0.58 GB MLA KV, got ${r.kvGB}`);
  assert.ok(r.gpuVramGB < 31.0, `Expected hybrid GPU VRAM under 31 GB, got ${r.gpuVramGB}`);
  assert.ok(r.hostRamGB > 380, `Expected host RAM > 380 GB, got ${r.hostRamGB}`);
});

test("Parallel slots (-np 2) doubles KV cache while keeping weights shared", () => {
  const m = MODELS.qwen3_32b;
  const np1 = computeVram(m, m.total, m.active, QUANTS.Q4_K_M, 32768, KV_PRECISIONS.q8_0, { slots: 1 });
  const np2 = computeVram(m, m.total, m.active, QUANTS.Q4_K_M, 32768, KV_PRECISIONS.q8_0, { slots: 2 });
  assert.equal(np1.weightsGB, np2.weightsGB);
  assert.ok(Math.abs(np2.kvGB - np1.kvGB * 2) < 1e-9);
});

test("Hybrid MoE offload (-ot) splits gpt-oss-120b into <12 GB GPU VRAM + DDR5 experts", () => {
  const m = MODELS.gpt_oss_120b;
  const r = computeVram(m, m.total, m.active, QUANTS.Q4_K_M, 32768, KV_PRECISIONS.q8_0, { moeOffload: true });
  assert.equal(r.moeOffload, true);
  assert.ok(r.gpuVramGB > 7 && r.gpuVramGB < 11, `Expected ~9.1 GB GPU VRAM, got ${r.gpuVramGB}`);
  assert.ok(r.hostRamGB > 60 && r.hostRamGB < 75, `Expected ~67 GB host DDR5, got ${r.hostRamGB}`);
});

test("Prefill physics model reflects RTX 5090 vs Mac Studio M4 Max compute gap", () => {
  const rtx5090 = HARDWARE_PROFILES.find((h) => h.id === "rtx_5090_32");
  const macStudio = HARDWARE_PROFILES.find((h) => h.id === "mac_studio_m4max_36");
  const pp5090 = estPrefill(rtx5090, 32.8);
  const ppMac = estPrefill(macStudio, 32.8);
  assert.ok(pp5090 > ppMac * 5, `Expected RTX 5090 prefill (${pp5090}) > 5x Mac Studio (${ppMac})`);

  const dec5090 = estDecode(rtx5090, 20.5, 2.15);
  assert.ok(dec5090 > 50 && dec5090 < 80, `Expected ~64 tok/s decode, got ${dec5090}`);
});

test("llama-server command synchronizes quant, KV precision, -np, and -ot", () => {
  const cmd = buildLlamaCommand(MODELS.gpt_oss_120b, "Q8_0", 32768, "q4_0", { slots: 2, moeOffload: true });
  assert.match(cmd, /gpt-oss-120b-Q8_0\.gguf/);
  assert.match(cmd, /-c 32768/);
  assert.match(cmd, /-ctk q4_0 -ctv q4_0/);
  assert.match(cmd, /-np 2/);
  assert.match(cmd, /-ot "\.ffn_\.\*_exps\.=CPU"/);
});
