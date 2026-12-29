<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/header-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/readme/header-light.svg">
    <img src="docs/assets/readme/header-light.svg" width="100%" alt="llama-modchip — Frontier models. Normal CPUs. Zero GPU.">
  </picture>
</p>

<h2 align="center">Frontier models. Normal CPUs. Zero GPU.</h2>

<p align="center">
  Running 30B to 763B open-weight MoE models usually demands racks of datacenter GPUs.
  <b>llama-modchip</b> (<code>v4.2.0</code>, Apache 2.0) layers bounded 0-GPU CPU-RAM MoE caching (<code>--moe-cache-cpu-mib</code>),
  donor-free <code>MaxQ</code> quantization, multi-ISA SIMD/Metal kernels, <code>RouteCrack 2.0</code> speculation, and hardened
  multi-node RAM pooling onto <code>llama.cpp</code> (<code>b13449</code>) behind one CLI and OpenAI-compatible SSE gateway —
  with SHA-256 verified binaries and raw JSON proof logs.
</p>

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

<p align="center">
  <b>5.87–6.44 tok/s</b> (DeepSeek-V4.1 763B in &lt;64 GiB, 0 GPU) ·
  <b>28.2–44.0 tok/s</b> (Qwen4-35B &amp; Nemotron-30B CPU) ·
  <b>111.6 / 249.8 tok/s</b> (Threadripper / M4 Max) ·
  <b>16.4–38.5 ms</b> (HARP restore)
</p>

---

## 30-second quickstart

Clone the latest release tag and let `./modchip setup` detect your RAM tier, verify checksums, and launch local chat:

```bash
git clone --branch v4.2.0 --depth 1 https://github.com/synchopate/llama-modchip.git
cd llama-modchip
./modchip setup
./modchip chat
```

Pass `--preset monza` for Inkling-2-Mini or `--preset unlimited-svg` for Vision-to-SVG. On a clean Linux machine without cloning manually, use the commit-pinned bootstrap (requires `git` unless `MODCHIP_ALLOW_UNVERIFIED_TAR=1` is exported):

```bash
curl -fsSL https://raw.githubusercontent.com/synchopate/llama-modchip/a27c5638afa6c51eb00df795d71406c7fca702ca/install.sh | MODCHIP_BOOTSTRAP_COMMIT=a27c5638afa6c51eb00df795d71406c7fca702ca bash
```

| Command | Action |
| :--- | :--- |
| `./modchip setup` | Detects RAM tier and CPU ISA, downloads verified GGUFs and binaries |
| `./modchip download-bin [--all-tools]` | Installs `v4.2.0` portable Linux `x86_64` binaries (`GLIBC <= 2.30`) |
| `./modchip cluster <subcmd>` | Orchestrates hardened multi-node LAN RAM pooling ([guide](docs/MULTI_NODE_CLUSTER.md)) |
| `./modchip start` / `stop` | Launches or stops `llama-server` (`:8789`) and fail-closed SSE gateway (`:8787`) |
| `./modchip chat` / `web` | Opens terminal chat or browser HUD at `http://127.0.0.1:8787` |
| `./modchip bench` / `eval` / `status` | Runs CPU speed benchmark, quality gate, or memory/THP check |

Need direct portable binary flags (`763B`, `64 GB`, `32 GB`, `Monza`) or pinned `SHA-256` checksums? See **[`docs/MODELS_AND_TIERS.md`](docs/MODELS_AND_TIERS.md)**.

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

| Capability | **llama-modchip v4.2.0** | Stock llama.cpp | Ollama | Cloud APIs |
| :--- | :--- | :--- | :--- | :--- |
| **763B MoE in `< 64 GiB` RAM (0 GPU)** | ✅ `5.87–6.44 tok/s` (`8.16` peak) | ✗ OOM / thrash | ✗ unsupported | — remote |
| **30B–35B MoE on 16–24 GB CPU** | ✅ `28.2–44.0 tok/s` | ◐ slower / swap | ◐ swap / OOM | — remote |
| **Hard RAM ceiling (`0 B` swap)** | ✅ `--moe-cache-cpu-mib` + `O_DIRECT` | ✗ unbounded mmap | ✗ unbounded mmap | — |
| **Instant prompt state restore** | ✅ `16.4–38.5 ms` (`HARP-Cache`) | ◐ slow recompute | ◐ slow recompute | ✅ server cache |
| **Built-in speculative decode** | ✅ `RouteCrack 2.0` (`+14–77%`) | ◐ manual draft | ✗ none | — |
| **Multi-node LAN RAM pooling** | ✅ hardened `./modchip cluster` | ◐ basic RPC | ✗ single host | — |
| **License & verifiable proof** | ✅ Apache 2.0 + SHA-256 + JSON | ✅ MIT | ✅ MIT | ✗ closed |

---

## Community CPU and Hybrid Leaderboard

Run **`./modchip bench`** (or **`windows\BENCHMARK_PC.bat`**) and **[Submit Your Scorecard](https://github.com/synchopate/llama-modchip/issues/new?template=cpu_benchmark_submission.yml)**. Two-second hardware readiness check (zero model download):

```bash
curl -sL https://raw.githubusercontent.com/synchopate/llama-modchip/v4.2.0/scripts/check_cpu_readiness.py | python3
```

| Hardware Platform (`CPU / SoC / Hybrid`) | Cores / Cache | Memory | Prefill (`tok/s`) | Decode Base | Decode Speculative | Contributor |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DeepSeek-V4.1-Flash-1214` (`763.2B`, `v4.2.0`)** | `16C` (`AVX-512`) | `59.08` to `61.57 GiB` (`0 B` swap, NVMe `O_DIRECT`) | **`10.00 to 10.18`** (`653p`) | **`5.60 tok/s`** (`N=1`) | **`5.87 RC2 / 6.44 DSpark`** (`8.16` peak) | `@synchopate` |
| **Threadripper PRO 5955WX (`Qwen3.8 176.5B`)** | `16C/32T` (`AVX2`) | `126 GB` 8-Ch DDR4 (`0 GPU`) | **`67.64`** (`-t 15`) | **`21.88 tok/s`** | **`24.33 tok/s`** (`82.2%` `RC2`) | `@jbeckman1974` ([#75](https://github.com/synchopate/llama-modchip/issues/75)) |
| **Ryzen 9 5900X (`Qwen3.8-MaxQ-32GB`, `v4.2.0`)** | `12C/24T` (`AVX2`, `-t 11`) | `31 GB` DDR4 (`26.66 GiB` RSS, `0 GPU`) | **`59.23`** (`-t 11`) | **`13.80 tok/s`** (`1508 ms`) | **`17.77 tok/s`** (`90.2%` `RC2`) | `@708-145` ([#88](https://github.com/synchopate/llama-modchip/issues/88)) |
| **Dual Xeon E5-2690 v4 (`Qwen3.8 176.5B`)** | `28C/56T` (`AVX2`, `-t 27`) | `126 GB` DDR4 (`46.66 GiB` RSS) | **`43.68`** (`-t 27`) | **`9.57 tok/s`** (`2432 ms`) | **`11.16 tok/s`** (`79.7%` `RC2`) | `@clarkshaeffer` ([#74](https://github.com/synchopate/llama-modchip/issues/74)) |
| **`Qwen3.8-MaxQ-64GB` on Zen 5 (`v3.1.1`)** | `16C` (`AVX-512`) | `60 GiB` cold cg (`48.35 GiB`, `pgsteal=0`) | **`72.0 to 100.1`** | **`8.78 ± 0.02 tok/s`** (`N=1`) | **`15.64 ± 0.05 agg / 22.00 W1`** (`15.34 / 21.38` uncapped) | `@synchopate` |
| **`Qwen3.8-MaxQ-32GB` on Zen 5 (`v3.1.1`)** | `16C` (`AVX-512`) | `28.5 GiB` cold cg (`28.26 GiB`, `pgsteal=0`) | **`101.3 to 112.9`** | **`10.00 ± 0.01 tok/s`** (`N=1`) | **`14.58 ± 0.32 agg / 15.31 W1`** | `@synchopate` |
| **`Inkling-2-Mini Monza-RS v3` (Zen 5)** | `16C` (`AVX-512`) | `14.34 GiB` GGUF (`0 GPU`) | **`227.43`** (`pp512`) | **`13.29 tok/s`** (`-t 16`) | **`13.87 tok/s`** (`-t 8` pinned) | `@synchopate` |
| **Apple M4 Max (`64 GB` Metal · `Nemotron Q4_0`)** | `16C + 40C Metal` | `64 GB` Unified | `23 ms TTFT` (~`451 pp`) | **`249.76 tok/s`** (`Stage 1`) | **`236.30 tok/s`** (`RC2`, `90.3%` acc) | `@jbeckman1974` ([#8](https://github.com/synchopate/llama-modchip/issues/8)) |
| **Threadripper PRO 7985WX (`Zen 4`)** | `64C/128T` (`8 CCDs`) | `256 GB` 8-Ch DDR5 (`0 GPU`) | **`386.00`** (`-t 32`) | **`73.84 to 80.14 tok/s`** | **`111.62 tok/s`** warm | `@aifartist` ([#1](https://github.com/synchopate/llama-modchip/issues/1#issuecomment-6595559921)) |
| **Threadripper 9960X (`Zen 5`, `VQ3-64`)** | `24C/48T` (`4 CCDs`) | `128 GB` 4-Ch DDR5 (`0 GPU`) | **`450.36`** (`-t 24`) | **`49.25 tok/s`** | **`54.43 tok/s`** | `@pedrosousabarreto` ([#40](https://github.com/synchopate/llama-modchip/issues/40#issuecomment-6916491282)) |
| **Ryzen 9 7945HX3D + RX 9070 XT (`Hybrid`)** | `16C` + `16 GB` Vulkan | `94 GB` DDR5 + `16 GB` VRAM | **`563.00`** (`256K`) | **`75.10 tok/s`** (`MXFP4`) | **`80.80 tok/s`** (`256K`) | Community ([`FAQ.md`](FAQ.md)) |
| **Ryzen 9 9955HX (`Zen 5` · `Nemotron 30B`)** | `16C/32T` (`64 MB` L3) | `74 GiB` (`0 GPU`) | **`241.0`** (`306.8` peak) | **`24.18 to 26.08 tok/s`** | **`28.20 agg / 42.18 W1`** / **`48.39 to 60.40`** (`M=7`) | `@synchopate` |
| **Apple M3 / M4 / M1 Max (`Metal`)** | `NEON + Metal` | `Unified` | **`860.13`** (`M4 Max`) | **`57.65 to 78.60 tok/s`** | **`71.31 to 78.60+ tok/s`** | `@austindixson` ([#24](https://github.com/synchopate/llama-modchip/pull/24)), `@khairullinr` ([#16](https://github.com/synchopate/llama-modchip/issues/16)) |
| **Apple M5 Max (`DSV4` legacy `Fractal`)** | `18C + 40C Metal` | `64 GB` LPDDR5X | **`169.40`** | **`27.00 tok/s`** (`tg128`) | **`20.70 to 23.60 tok/s`** | `@notactuallytreyanastasio` ([`dsv4-m5max.md`](apple-silicon/results/dsv4-m5max.md)) |
| **Apple M4 Pro (`14C+20C`)** | `24 GB` Unified | `0 Swap` (`128K`) | **`256.0 to 549.0`** | **`47.0 to 48.0 tok/s`** | **`49.0+ tok/s`** | `@jarorosFork` ([`apple-silicon/`](apple-silicon/README.md)) |
| **AWS Graviton3 `m7g.2xlarge`** | `8 vCPU` (`SVE-256`) | `31 GB` DDR5 (`0 GPU`) | **`101.67`** (`-t 8`) | **`41.05 tok/s`** | **`44.97 tok/s`** | `@gerchik` ([#2](https://github.com/synchopate/llama-modchip/issues/2)) |
| **EPYC 7402P / Ryzen 9950X3D / 9950X / 7950X** | `16–24C` (`AVX2/AVX-512`) | `62–128 GB` RAM (`0 GPU`) | **`58.4 to 158.73`** | **`7.93 to 27.29 tok/s`** | **`10.12 to 31.22 tok/s`** | `#6`, `#33`, `#5`, `#44/#45` |
| **Dual Xeon E5-2690 v4 / 5600X / 5700X / 125H / 5700U** | `6–28C` | `15–128 GB` RAM (`0 GPU`) | **`21.1 to 101.93`** | **`7.6 to 19.85 tok/s`** | **`10.4 to 21.58 tok/s`** | `#37`, `#17`, `#23`, `#18`, `#50` |
| **`DSV4-Flash 284B` (`9955HX` / `9800X3D` `1M`)** | `8–16C` (`Zen 5`) | `74 GiB` / `64 GB` DDR5 | **`21.3 to 44.36`** | **`6.80 tok/s`** (`N=1`) | **`7.79 agg / 12.31 W1`** | `@synchopate`, `@MR1KRAKEN` ([PR #27](https://github.com/synchopate/llama-modchip/pull/27)) |
| **`[Open]` Turin / Granite Rapids / Graviton4** | `16–192C` | `8–12 Ch` | Open Slot | `Qwen3.8` / `DS-V4 284B` | `RouteCrack 2.0` | **[Submit Run](https://github.com/synchopate/llama-modchip/issues/new?template=cpu_benchmark_submission.yml)** |

---

## Honest scope & trade-offs

- **Built for:** Engineers, researchers, and local-AI users running 16 to 64 GB laptops, desktops, Mac Studios, or small LAN clusters who want single-user (`-np 1`) interactive speeds on 30B to 763B open-weight MoE models with zero GPU or modest VRAM.
- **Not built for:** High-concurrency multi-user production APIs (GPU clusters remain far better for batched serving) or workflows that cannot accept any quantization error relative to BF16.
- **Real limits:** Sub-2.5-bit compression trades measurable perplexity and KL divergence for memory fit (reported openly alongside greedy SHA-256 parity in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)); the 763B NVMe MoE cache requires 1 to 2 turns to warm up before reaching `94%–95.5%` hit rates.

---

## Documentation & deep dives

- **[Models, RAM Tiers & Pinned SHA-256](docs/MODELS_AND_TIERS.md)** — all 9 model families, direct portable binary launch commands, and full checksums
- **[Empirical Signal Fidelity & Benchmarks](docs/BENCHMARKS.md)** — reconciled speed, PPL/KLD, cold-cache cgroup v2, and raw JSON proof logs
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
