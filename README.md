<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/header-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/readme/header-light.svg">
    <img src="docs/assets/readme/header-light.svg" width="100%" alt="llama-modchip — Frontier models. Normal CPUs. Zero GPU.">
  </picture>
</p>

## Frontier models. Normal CPUs. Zero GPU.

Run frontier-size open models on a normal CPU, in RAM you already own. **llama-modchip** (`v4.2.0`, Apache 2.0) layers a bounded CPU-RAM MoE cache, donor-free `MaxQ` quantization, `RouteCrack 2.0` speculation, and multi-node RAM pooling onto `llama.cpp` (`b13449`) behind one CLI — with SHA-256 binaries and raw JSON proof logs.

<p align="center">
  <a href="https://github.com/synchopate/llama-modchip/releases/tag/v4.2.0"><img src="https://img.shields.io/badge/Download-v4.2.0_Binaries-e85d22?style=for-the-badge" height="38" alt="Download v4.2.0 Binaries"></a>
  <a href="#30-second-quickstart"><img src="https://img.shields.io/badge/Quickstart-30_Seconds-16181d?style=for-the-badge" height="38" alt="30-Second Quickstart"></a>
  <a href="paper/llama-modchip-paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper-PDF-4f46e5?style=for-the-badge" height="38" alt="Technical Paper PDF"></a>
  <a href="https://huggingface.co/collections/Synchopate/maxq-cpu-frontier-fleet-v420-6afb6e2d63dfd573b4b1a95f"><img src="https://img.shields.io/badge/Hugging_Face-MaxQ_Fleet-eab308?style=for-the-badge" height="38" alt="Hugging Face MaxQ Fleet"></a>
</p>

<p align="center">
  <a href="#30-second-quickstart">Quickstart</a> ·
  <a href="docs/MODELS_AND_TIERS.md">Models &amp; RAM Tiers</a> ·
  <a href="#community-cpu-and-hybrid-leaderboard">Community Leaderboard</a> ·
  <a href="docs/BENCHMARKS.md">Full Benchmarks</a> ·
  <a href="docs/WHATS_NEW.md">What Is New</a> ·
  <a href="docs/HARDWARE_OPTIMIZATIONS.md">Hardware &amp; SIMD</a> ·
  <a href="docs/MULTI_NODE_CLUSTER.md">Multi-Node Cluster</a> ·
  <a href="docs/CLUSTER_AND_ECOSYSTEM.md">Darwin &amp; Ecosystem</a> ·
  <a href="FAQ.md">FAQ</a>
</p>

- **5.87–6.44 tok/s** — DeepSeek-V4.1 763B in `< 64 GiB` RAM, 0 GPU
- **28.2–44.0 tok/s** — 30B–35B MoE on standard 16–24 GB CPUs
- **16.4–38.5 ms** — HARP prompt state restore

---

## 30-second quickstart

Clone the latest release tag and let `./modchip setup` detect your RAM tier, verify checksums, and launch local chat:

```bash
git clone --branch v4.2.0 --depth 1 https://github.com/synchopate/llama-modchip.git
cd llama-modchip
./modchip setup
./modchip chat
```

Pass `--preset monza` for Inkling-2-Mini or `--preset unlimited-svg` for Vision-to-SVG.

| Command | Action |
| :--- | :--- |
| `./modchip setup` | Detects RAM tier and CPU ISA, downloads verified GGUFs and binaries |
| `./modchip download-bin [--all-tools]` | Installs `v4.2.0` portable Linux `x86_64` binaries (`GLIBC <= 2.30`) |
| `./modchip cluster <subcmd>` | Orchestrates hardened multi-node LAN RAM pooling ([guide](docs/MULTI_NODE_CLUSTER.md)) |
| `./modchip start` / `stop` | Launches or stops `llama-server` (`:8789`) and fail-closed SSE gateway (`:8787`) |
| `./modchip chat` / `web` | Opens terminal chat or browser HUD at `http://127.0.0.1:8787` |
| `./modchip bench` / `eval` / `status` | Runs CPU speed benchmark, quality gate, or memory/THP check |

Alternative install (`curl` commit-pinned script), direct portable binary flags, and pinned `SHA-256` checksums are in **[`docs/MODELS_AND_TIERS.md`](docs/MODELS_AND_TIERS.md#2-alternative-install-commit-pinned-script)**.

---

## Pick your RAM tier

Every preset targets a strict memory ceiling at `32K` context with `0 B` swap (16-core AMD Zen 5 reference, 0 GPU):

| Machine RAM | Flagship Models | Measured CPU Speed (0 GPU) | Full Matrix & Flags |
| :--- | :--- | :--- | :---: |
| **8–24 GB Laptop / Mini-PC** | Qwen4-35B-A3B · Nemotron-30B · Inkling-2-Mini · Unlimited-SVG | **28.2–44.0 tok/s** (`85–100` SVG) | [Models & Tiers](docs/MODELS_AND_TIERS.md) |
| **32 GB Workstation** | Qwen3.8-MaxQ-32GB · Darwin Reverse Engineering (Frozen) | **14.6–15.3 tok/s** (`28.26 GiB` cap) | [Models & Tiers](docs/MODELS_AND_TIERS.md) |
| **64 GB Mini-PC / Server** | DeepSeek-V4.1 763B · DeepSeek-V4 284B · Qwen3.8-MaxQ-64GB | **5.9–22.0 tok/s** (`0 B` swap) | [Models & Tiers](docs/MODELS_AND_TIERS.md) |

---

## How llama-modchip compares

Every `llama-modchip` capability below links directly to its published benchmark log or documentation:

| Capability | **llama-modchip v4.2.0** | Stock llama.cpp | Ollama | Cloud APIs |
| :--- | :--- | :--- | :--- | :--- |
| **763B MoE in `< 64 GiB` RAM (0 GPU)** | ✅ `5.87–6.44 tok/s` ([JSON proof](benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json)) | OS-managed `mmap` | Standard `llama.cpp` path | Remote hosted |
| **30B–35B MoE on 16–24 GB CPU** | ✅ `28.2–44.0 tok/s` ([benchmarks](docs/BENCHMARKS.md#3-routecrack-20-v311-4-workload-head-to-head-16c-zen-5-0-gpu-t0)) | Standard GGUF kernels | Standard `llama.cpp` path | Remote hosted |
| **Bounded CPU MoE cache (`0 B` swap)** | ✅ `--moe-cache-cpu-mib` + `O_DIRECT` ([methodology](docs/BENCHMARK_METHODOLOGY.md)) | Relies on OS page cache | Relies on OS page cache | — |
| **Fast prompt state restore** | ✅ `16.4–38.5 ms` `HARP-Cache` ([restore data](docs/BENCHMARKS.md#6-historical-v30-baseline--devshm-hybrid-state-restore-19-to-385-ms)) | Slot save / restore | Prompt keep-alive | Provider prompt cache |
| **Built-in speculative decode** | ✅ `RouteCrack 2.0` `+14–77%` ([JSON logs](docs/BENCHMARKS.md#3-routecrack-20-v311-4-workload-head-to-head-16c-zen-5-0-gpu-t0)) | Draft / lookup CLI flags | Single-model default | Provider-managed |
| **Multi-node LAN RAM pooling** | ✅ Hardened `./modchip cluster` ([guide](docs/MULTI_NODE_CLUSTER.md)) | Manual `llama-rpc` setup | Single-node focus | — |
| **License & verifiable proof** | ✅ Apache 2.0 · SHA-256 · JSON ([checksums](docs/MODELS_AND_TIERS.md#4-pinned-fleet-gguf-binary--patch-sha-256-checksums-modchip-checksums)) | ✅ MIT | ✅ MIT | Proprietary |

---

## Community CPU and Hybrid Leaderboard

Top 5 cross-platform highlights below. Run **`./modchip bench`** (or **`windows\BENCHMARK_PC.bat`**) and **[Submit Your Scorecard](https://github.com/synchopate/llama-modchip/issues/new?template=cpu_benchmark_submission.yml)**:

| Hardware Platform (`CPU / SoC / Hybrid`) | Cores / Cache | Memory | Prefill (`tok/s`) | Decode Base | Decode Speculative | Contributor |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DeepSeek-V4.1-Flash-1214` (`763.2B`, `v4.2.0`)** | `16C` (`AVX-512`) | `59.08–61.57 GiB` (`0 B` swap) | **`10.00–10.18`** | **`5.60 tok/s`** | **`5.87 RC2 / 6.44 DSpark`** (`8.16` pk) | `@synchopate` |
| **Threadripper PRO 5955WX (`Qwen3.8 176.5B`)** | `16C/32T` (`AVX2`) | `126 GB` 8-Ch DDR4 (`0 GPU`) | **`67.64`** | **`21.88 tok/s`** | **`24.33 tok/s`** (`82.2%` `RC2`) | `@jbeckman1974` ([#75](https://github.com/synchopate/llama-modchip/issues/75)) |
| **Ryzen 9 5900X (`Qwen3.8-MaxQ-32GB`, `v4.2.0`)** | `12C/24T` (`AVX2`) | `31 GB` DDR4 (`26.66 GiB` RSS) | **`59.23`** | **`13.80 tok/s`** | **`17.77 tok/s`** (`90.2%` `RC2`) | `@708-145` ([#88](https://github.com/synchopate/llama-modchip/issues/88)) |
| **Threadripper PRO 7985WX (`Zen 4`)** | `64C/128T` (`8 CCDs`) | `256 GB` 8-Ch DDR5 (`0 GPU`) | **`386.00`** | **`73.84–80.14 tok/s`** | **`111.62 tok/s`** warm | `@aifartist` ([#1](https://github.com/synchopate/llama-modchip/issues/1#issuecomment-6595559921)) |
| **Apple M4 Max (`64 GB` Metal · `Nemotron Q4_0`)** | `16C + 40C Metal` | `64 GB` Unified | `~451` (`23 ms` TTFT) | **`249.76 tok/s`** | **`236.30 tok/s`** (`90.3%` `RC2`) | `@jbeckman1974` ([#8](https://github.com/synchopate/llama-modchip/issues/8)) |

👉 **[Full leaderboard (all 21 verified community & reference runs)](docs/BENCHMARKS.md#community-cpu-and-hybrid-leaderboard)** · 2-second CPU readiness check in [`docs/HARDWARE_OPTIMIZATIONS.md`](docs/HARDWARE_OPTIMIZATIONS.md).

---

## Community Contributors & Merged PRs

`llama-modchip` is strengthened by **26 merged external pull requests** across CPU/SIMD kernels, Apple Metal, Windows, Nix, and gateway reliability:

| Contributor | Merged PRs | Key Engineering Contributions |
| :--- | :---: | :--- |
| **[`@PStarH`](https://github.com/PStarH)** | `15` | `11.3x` `HARP-Cache` FNV-1a & O(1) radix/LRU ([`#61`](https://github.com/synchopate/llama-modchip/pull/61), [`#56`](https://github.com/synchopate/llama-modchip/pull/56)), vectorized RoPE & EAKV Q4_0 ([`#55`](https://github.com/synchopate/llama-modchip/pull/55)), macOS `vm_stat` readiness ([`#54`](https://github.com/synchopate/llama-modchip/pull/54)), `trunk-q4`/`q5` quant profiles ([`#49`](https://github.com/synchopate/llama-modchip/pull/49)), gateway & RouteCrack C++17 fixes ([`#41`](https://github.com/synchopate/llama-modchip/pull/41)–[`#85`](https://github.com/synchopate/llama-modchip/pull/85)) |
| **[`@aldonation-gif`](https://github.com/aldonation-gif)** | `7` | AVX2+VNNI 8x4 panel GEMM & UB fixes ([`#66`](https://github.com/synchopate/llama-modchip/pull/66), [`#69`](https://github.com/synchopate/llama-modchip/pull/69)), AVX2/FMA/F16C quantized & GQA-batched FlashAttention ([`#65`](https://github.com/synchopate/llama-modchip/pull/65), [`#71`](https://github.com/synchopate/llama-modchip/pull/71)), 4-row batched MoE repacked GEMM ([`#70`](https://github.com/synchopate/llama-modchip/pull/70)), Inkling-2 AVX2/VNNI fallbacks & SIMD `rms_norm` ([`#68`](https://github.com/synchopate/llama-modchip/pull/68), [`#67`](https://github.com/synchopate/llama-modchip/pull/67)) |
| **[`@austindixson`](https://github.com/austindixson)** | `1` | Apple Silicon `Q2_0` **2x faster Metal decode kernel**, stronger tests, `gguf-py` block size & macOS script wiring ([`#24`](https://github.com/synchopate/llama-modchip/pull/24)) |
| **[`@MR1KRAKEN`](https://github.com/MR1KRAKEN)** | `1` | Windows patched-engine build and launcher for Fractal `Q2_0` GGUFs ([`#27`](https://github.com/synchopate/llama-modchip/pull/27)) |
| **[`@gmodena`](https://github.com/gmodena)** | `1` | Minimal `flake.nix` reproducible Nix build for `x86_64` and `aarch64` Linux ([`#52`](https://github.com/synchopate/llama-modchip/pull/52)) |
| **[`@eatingDream`](https://github.com/eatingDream)** | `1` | Gateway `ThinkBlockFilter` partial opening-tag buffering & lazy text-block emission ([`#87`](https://github.com/synchopate/llama-modchip/pull/87)) |

Want to contribute a kernel optimization, platform fix, or benchmark? See **[`CONTRIBUTING.md`](CONTRIBUTING.md)** and **[full ecosystem & benchmark acknowledgments](docs/CLUSTER_AND_ECOSYSTEM.md)**.

---

## Honest scope & trade-offs

- **Built for:** Engineers, researchers, and local-AI users running 16 to 64 GB laptops, desktops, Mac Studios, or small LAN clusters who want single-user (`-np 1`) interactive speeds on 30B to 763B open-weight MoE models with zero GPU or modest VRAM.
- **Not built for:** High-concurrency multi-user production APIs (GPU clusters remain far better for batched serving) or workflows that cannot accept any quantization error relative to BF16.
- **Real limits:** Sub-2.5-bit compression trades measurable perplexity and KL divergence for memory fit (reported openly alongside greedy SHA-256 parity in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)); the 763B NVMe MoE cache requires 1 to 2 turns to warm up before reaching `94%–95.5%` hit rates.

---

## Documentation & deep dives

- **[Models, RAM Tiers & Alternative Install](docs/MODELS_AND_TIERS.md)** — all 9 model families, commit-pinned script, direct binary flags, and `SHA-256` checksums
- **[Empirical Signal Fidelity & Full Leaderboard](docs/BENCHMARKS.md)** — all 21 community runs, reconciled speed, PPL/KLD, cold-cache cgroup v2, and raw JSON proof logs
- **[What Is New (`v4.2.0`) & Source Build](docs/WHATS_NEW.md)** — `v4.2.0` 763B MoE cache, `v4.1.1` security hardening, `v3.0–v4.1.0` stack, repo tree & compilation
- **[Hardware & Processor Optimizations](docs/HARDWARE_OPTIMIZATIONS.md)** — Zen 5, Threadripper, Vulkan, Windows CUDA, Apple Silicon Metal, ARM64
- **[Multi-Node LAN Cluster](docs/MULTI_NODE_CLUSTER.md)** — pool system RAM across everyday Linux/Mac machines over Ethernet
- **[Companion Darwin Track, Ecosystem & Contributors](docs/CLUSTER_AND_ECOSYSTEM.md)** — Darwin Continual Learning (`OOD-454`, frozen GGUF, Colab), press/coverage & full acknowledgments

---

<p align="center">
  <a href="docs/BENCHMARK_METHODOLOGY.md">Benchmark Methodology</a> ·
  <a href="RELEASE_NOTES.md">Release Notes</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="SECURITY.md">Security Policy</a> ·
  <a href="docs/OPT_IN_SECURITY_MODELS.md">Opt-In Security Models</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="FAQ.md">FAQ</a> ·
  <a href="https://github.com/synchopate/darwin-ood454-scorecard">Darwin OOD-454 Scorecard</a>
</p>
