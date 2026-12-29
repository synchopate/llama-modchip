# What Is New, Core Stack & Source Build (`v3.0` to `v4.2.0`)

> **Back to:** [Main Overview (`README.md`)](../README.md) · [Release Notes (`RELEASE_NOTES.md`)](../RELEASE_NOTES.md) · [Architecture (`ARCHITECTURE.md`)](../ARCHITECTURE.md) · [Benchmarks (`docs/BENCHMARKS.md`)](BENCHMARKS.md)

---

## 1. `v4.2.0` (`llama.cpp @ 0e66caddc` / `b13449`)

- **0-GPU CPU-RAM MoE Cache (`--moe-cache-cpu-mib`, `O_DIRECT`, `classlru`):** Runs disk-backed frontier MoE models much larger than host RAM inside a bounded 2 MiB-aligned anonymous slot bank (`MADV_HUGEPAGE`, `O_DIRECT` avoiding page-cache double buffering, `classlru` default eviction with `tinylfu`/`lru` overrides, prefill bypass with per-layer `MADV_DONTNEED` page release, and selective dense `CPU_REPACK` via `no_moe_repack`). On `DeepSeek-V4.1-Flash-1214` (`763.2B`, `213.45 GiB` on disk), runs inside `< 64 GiB` RAM (`59.08` to `61.57 GiB` `VmHWM`, `0 B` swap) at **`5.87 tok/s`** warm (`6.88` peak, `95.51%` hit rate, `-27.1%` NVMe I/O) with zero-RAM `RouteCrack 2.0`, and up to **`6.44 tok/s`** warm (**`8.16 tok/s`** 3s peak, `3/3` bit-exact `SHA-256` parity) with `DSpark + target SF1Bit`.
- **Natively Baked `SF1Bit` EOS/EOM Pinning, `96 MiB` Auto-OCB & Exact `DFlash`/`DSpark` Draft Head:** Merges Stage-2 pinning of `token_eos()`, `token_eot()`, `token_eom()`, `is_eog()`, and control tokens directly into [`patches/llama-modchip-v4.2.0.patch`](../patches/llama-modchip-v4.2.0.patch) (no separate additive patch needed), raises the auto-OCB threshold to `96 MiB` so sub-96 MiB sign tables stay full-width without OCB approximation, and bypasses SF1Bit screening on masked-diffusion `DFlash`/`DSpark` draft heads while accelerating the target LM head.
- **Rebased Upstream `b13449` + Multi-Node RPC Cluster & Full `v4.1.1` Security Parity:** Rebases onto `ggml-org/llama.cpp @ 0e66caddc` (`b13449`, preserving `GGML_TYPE_PTQ1_0 = 143` alongside zero-collision `44`/`45`, `165/165` `test-llama-archs` PASS, `GLIBC <= 2.30`), ships the rebased multi-node RPC cluster patch ([`patches/modchip-rpc-cluster.patch`](../patches/modchip-rpc-cluster.patch), `./modchip cluster`, [guide](MULTI_NODE_CLUSTER.md)), and carries forward all `v4.1.1` gateway, launcher, and installer security hardening.

---

## 2. `v4.1.1` Security Hardening (`c95c3a6d`, PRs #77 to #83)

- Enforces fail-closed non-loopback SSE gateway API keys, sanitizes GGUF metadata and generated launchers, pins the curl installer to commit SHAs, adds a CI check for `trust_remote_code=False`, guards `flake.lock`, and publishes [`SECURITY.md`](../SECURITY.md) and [`CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## 3. Portable Engine & Core Stack (`v3.0` to `v4.1.0`)

1. **L3-Resident `SF1Bit-OCB` & Page-Cache Release (`v4.1.0`):** `SF1Bit-OCB` keeps large-vocabulary bitplanes in `18.9 MiB` of L3 cache, `MODCHIP_REPACK_RELEASE_MMAP=1` drops major disk faults by `68.9%`, fused AVX-512 `KDA` passes `98/98` checks, and `MODCHIP_SLIM_TRUNK=1|2` adds opt-in trunk slimming.
2. **Physical DDR5 Weight Elimination (`--sparse-relu2`, `Smart-L3`, `v4.0.1`):** 1-bit `W_up` screening plus column-major `W_down^T` sparse AXPY skips inactive ReLU MoE weights while freeing `6.00 GiB` of original mmap pages via `madvise(MADV_DONTNEED)`.
3. **Stockfish 2-Stage 1-Bit LM Head (`--sf1bit-lmhead`, `v3.5.0`):** Screens large vocabularies with XNOR+POPCNT and re-scores top-256/512 candidates in original precision.
4. **Native `Qwen4-35B-A3B`, `SealKV`, `--loop-adapter`, & `--ple` Engrams (`v3.3.0` to `v3.4.0`):** Adds AVX-512 Hyper-Connection kernels, auto `hc_*` `Q8_0` repacking, native `SealKV` on sparse attention, pure-CPU `--loop-adapter` (`B2+` pullback), and drop-in `--ple` engram shards.
5. **`Inkling-2-Mini` Panel GEMM, Fusion & Opt-In `LoopCD` (`v3.2.1` to `v3.2.5`):** Adds `16x8` AVX-512 and `8x4` AVX2/AVX-VNNI panel GEMMs, fused `Inkling-2` graph ops, and opt-in contrastive loop decoding (`LoopCD`).
6. **Quantized Split-KV & Native HARP-Cache v2 (`v3.2.0`):** Unlocks multi-thread Split-KV decode for `Q8_0/Q4_0` caches and adds an in-engine chained FNV-64 Radix cache with `/dev/shm` slot restore.
7. **`RouteCrack 2.0`, Zero-Collision ABI (`44`/`45`), & Zero-Copy `--repack` (`v3.0` to `v3.1.1`):** Preserves upstream `ggml` enums `41..43` untouched alongside `FRACTAL_64` (`44`) and `VQ3_64` (`45`), removes 3D MoE heap duplication, and drives speculation with an `832 B` L1 Micro-Arbiter.

---

## 4. Repository Structure & Source Compilation

```text
llama-modchip/
├── modchip                                    # Unified CLI (setup | download-bin | cluster | start | chat | bench | eval | web | claude)
├── install.sh                                 # Zero-to-Running Installer (pinned HF SHAs, git integrity check)
├── release_manifest.json                      # Canonical Manifest (v4.2.0 artifacts, ABI 41..45 & 143, benchmark links)
├── patches/
│   ├── llama-modchip-v4.2.0.patch             # Unified v4.2.0 engine patch onto llama.cpp @ 0e66caddc (b13449)
│   ├── modchip-rpc-cluster.patch              # Additive hardened multi-node RPC patch (GGML_RPC=ON, rebased on b13449)
│   └── archive/                               # Archived v3.0 to v4.1.0 & superseded additive patches
├── scripts/                                   # Builders, preflight checks, GGUF profiler, modchip_cluster.py, chat & readiness
├── speculative/                               # RouteCrack 2.0, L1 Micro-Arbiter, HARP Radix, & 3-ISA ASan/UBSan tests
├── gateway/sse_gateway.py                     # Fail-closed SSE Proxy + HARP-Cache + Dark-Mode Web HUD (:8787)
├── kv_cache/                                  # HARP-Cache & Entropy-Adaptive KV Compression + unit tests
├── apple-silicon/ | windows/ | fedora/        # Platform builders & launchers
├── paper/                                     # Technical paper PDF, LaTeX source, figures, & arXiv tarball
├── benchmarks/                                # Quality Gate reports, evaluators & raw JSON logs
└── docs/                                      # BENCHMARK_METHODOLOGY.md, MULTI_NODE_CLUSTER.md, model & hardware guides
```

Build from source (applies `llama-modchip-v4.2.0.patch`, and when `GGML_RPC=ON`, `modchip-rpc-cluster.patch`):

```bash
./scripts/build_zen5_llama.sh ./workspace/llama.cpp
```
