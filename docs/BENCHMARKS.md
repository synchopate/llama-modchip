# Empirical Signal Fidelity, Full Leaderboard & End-to-End Benchmarks (`v4.2.0`)

> **Back to:** [Main Overview (`README.md`)](../README.md) · [Benchmark Methodology (`docs/BENCHMARK_METHODOLOGY.md`)](BENCHMARK_METHODOLOGY.md) · [Quality Gate (`benchmarks/QUALITY_GATE_VQ3_64.md`)](../benchmarks/QUALITY_GATE_VQ3_64.md) · [Models & Tiers (`docs/MODELS_AND_TIERS.md`)](MODELS_AND_TIERS.md)

Pure-CPU reference runs execute on a single 16-core AMD Ryzen 9 9955HX with `64 MiB` L3 and `0 GPU`. Every headline number links directly to raw JSON proof logs in [`benchmarks/results/`](../benchmarks/results/).

---

## Community CPU and Hybrid Leaderboard

All 21 verified community and reference runs. Run **`./modchip bench`** (or **`windows\BENCHMARK_PC.bat`**) and **[Submit Your Scorecard](https://github.com/synchopate/llama-modchip/issues/new?template=cpu_benchmark_submission.yml)**:

| Hardware Platform (`CPU / SoC / Hybrid`) | Cores / Cache | Memory | Prefill (`tok/s`) | Decode Base | Decode Speculative | Contributor |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DeepSeek-V4.1-Flash-1214` (`763.2B`, `v4.2.0`)** | `16C` (`AVX-512`) | `59.08` to `61.57 GiB` (`0 B` swap, NVMe `O_DIRECT`) | **`10.00 to 10.18`** (`653p`) | **`5.60 tok/s`** (`N=1`) | **`5.87 RC2 / 6.44 DSpark`** (`8.16` peak) | `@synchopate` |
| **Threadripper PRO 5955WX (`Qwen3.8 176.5B`)** | `16C/32T` (`AVX2`) | `126 GB` 8-Ch DDR4 (`0 GPU`) | **`67.64`** (`-t 15`) | **`21.88 tok/s`** | **`24.33 tok/s`** (`82.2%` `RC2`) | `@jbeckman1974` ([#75](https://github.com/synchopate/llama-modchip/issues/75)) |
| **Ryzen 9 7950X (`Qwen3.8-MaxQ-64GB`, `v4.2.0`)** | `16C/32T` (`AVX-512`, `-t 15`) | `62 GB` DDR5 (`45.03 GiB` RSS, `0 GPU`) | **`18.76`** (`-t 15`) | **`21.01 tok/s`** (`219 ms`) | **`22.15 tok/s`** (`89.2%` `RC2`) | `@danc86` ([#89](https://github.com/synchopate/llama-modchip/issues/89)) |
| **Ryzen 9 5900X (`Qwen3.8-MaxQ-32GB`, `v4.2.0`)** | `12C/24T` (`AVX2`, `-t 11`) | `31 GB` DDR4 (`26.66 GiB` RSS, `0 GPU`) | **`59.23`** (`-t 11`) | **`13.80 tok/s`** (`1508 ms`) | **`17.77 tok/s`** (`90.2%` `RC2`) | `@708-145` ([#88](https://github.com/synchopate/llama-modchip/issues/88)) |
| **Dual Xeon E5-2690 v4 (`Qwen3.8 176.5B`)** | `28C/56T` (`AVX2`, `-t 27`) | `126 GB` DDR4 (`46.66 GiB` RSS) | **`43.68`** (`-t 27`) | **`9.57 tok/s`** (`2432 ms`) | **`11.16 tok/s`** (`79.7%` `RC2`) | `@clarkshaeffer` ([#74](https://github.com/synchopate/llama-modchip/issues/74)) |
| **`Qwen3.8-MaxQ-64GB` on Zen 5 (`v3.1.1`)** | `16C` (`AVX-512`) | `60 GiB` cold cg (`48.35 GiB`, `pgsteal=0`) | **`72.0 to 100.1`** | **`8.78 ± 0.02 tok/s`** (`N=1`) | **`15.64 ± 0.05 agg / 22.00 W1`** (`15.34 / 21.38` uncapped) | `@synchopate` |
| **`Qwen3.8-MaxQ-32GB` on Zen 5 (`v3.1.1`)** | `16C` (`AVX-512`) | `28.5 GiB` cold cg (`28.26 GiB`, `pgsteal=0`) | **`101.3 to 112.9`** | **`10.00 ± 0.01 tok/s`** (`N=1`) | **`14.58 ± 0.32 agg / 15.31 W1`** | `@synchopate` |
| **`Inkling-2-Mini Monza-RS v3` (Zen 5)** | `16C` (`AVX-512`) | `14.34 GiB` GGUF (`0 GPU`) | **`227.43`** (`pp512`) | **`13.29 tok/s`** (`-t 16`) | **`13.87 tok/s`** (`-t 8` pinned) | `@synchopate` |
| **Apple M4 Max (`64 GB` Metal · `Nemotron Q4_0`)** | `16C + 40C Metal` | `64 GB` Unified | `23 ms TTFT` (~`451 pp`) | **`249.76 tok/s`** (`Stage 1`) | **`236.30 tok/s`** (`RC2`, `90.3%` acc) | `@jbeckman1974` ([#8](https://github.com/synchopate/llama-modchip/issues/8)) |
| **Threadripper PRO 7985WX (`Zen 4`)** | `64C/128T` (`8 CCDs`) | `256 GB` 8-Ch DDR5 (`0 GPU`) | **`386.00`** (`-t 32`) | **`73.84 to 80.14 tok/s`** | **`111.62 tok/s`** warm | `@aifartist` ([#1](https://github.com/synchopate/llama-modchip/issues/1#issuecomment-6595559921)) |
| **Threadripper 9960X (`Zen 5`, `VQ3-64`)** | `24C/48T` (`4 CCDs`) | `128 GB` 4-Ch DDR5 (`0 GPU`) | **`450.36`** (`-t 24`) | **`49.25 tok/s`** | **`54.43 tok/s`** | `@pedrosousabarreto` ([#40](https://github.com/synchopate/llama-modchip/issues/40#issuecomment-6916491282)) |
| **Ryzen 9 7945HX3D + RX 9070 XT (`Hybrid`)** | `16C` + `16 GB` Vulkan | `94 GB` DDR5 + `16 GB` VRAM | **`563.00`** (`256K`) | **`75.10 tok/s`** (`MXFP4`) | **`80.80 tok/s`** (`256K`) | Community ([`FAQ.md`](../FAQ.md)) |
| **Ryzen 9 9955HX (`Zen 5` · `Nemotron 30B`)** | `16C/32T` (`64 MB` L3) | `74 GiB` (`0 GPU`) | **`241.0`** (`306.8` peak) | **`24.18 to 26.08 tok/s`** | **`28.20 agg / 42.18 W1`** / **`48.39 to 60.40`** (`M=7`) | `@synchopate` |
| **Apple M3 / M4 / M1 Max (`Metal`)** | `NEON + Metal` | `Unified` | **`860.13`** (`M4 Max`) | **`57.65 to 78.60 tok/s`** | **`71.31 to 78.60+ tok/s`** | `@austindixson` ([#24](https://github.com/synchopate/llama-modchip/pull/24)), `@khairullinr` ([#16](https://github.com/synchopate/llama-modchip/issues/16)) |
| **Apple M5 Max (`DSV4` legacy `Fractal`)** | `18C + 40C Metal` | `64 GB` LPDDR5X | **`169.40`** | **`27.00 tok/s`** (`tg128`) | **`20.70 to 23.60 tok/s`** | `@notactuallytreyanastasio` ([`dsv4-m5max.md`](../apple-silicon/results/dsv4-m5max.md)) |
| **Apple M4 Pro (`14C+20C`)** | `24 GB` Unified | `0 Swap` (`128K`) | **`256.0 to 549.0`** | **`47.0 to 48.0 tok/s`** | **`49.0+ tok/s`** | `@jarorosFork` ([`apple-silicon/`](../apple-silicon/README.md)) |
| **AWS Graviton3 `m7g.2xlarge`** | `8 vCPU` (`SVE-256`) | `31 GB` DDR5 (`0 GPU`) | **`101.67`** (`-t 8`) | **`41.05 tok/s`** | **`44.97 tok/s`** | `@gerchik` ([#2](https://github.com/synchopate/llama-modchip/issues/2)) |
| **EPYC 7402P / Ryzen 9950X3D / 9950X / 7950X** | `16–24C` (`AVX2/AVX-512`) | `62–128 GB` RAM (`0 GPU`) | **`58.4 to 158.73`** | **`7.93 to 27.29 tok/s`** | **`10.12 to 31.22 tok/s`** | `#6`, `#33`, `#5`, `#44/#45` |
| **Dual Xeon E5-2690 v4 / 5600X / 5700X / 125H / 5700U** | `6–28C` | `15–128 GB` RAM (`0 GPU`) | **`21.1 to 101.93`** | **`7.6 to 19.85 tok/s`** | **`10.4 to 21.58 tok/s`** | `#37`, `#17`, `#23`, `#18`, `#50` |
| **`DSV4-Flash 284B` (`9955HX` / `9800X3D` `1M`)** | `8–16C` (`Zen 5`) | `74 GiB` / `64 GB` DDR5 | **`21.3 to 44.36`** | **`6.80 tok/s`** (`N=1`) | **`7.79 agg / 12.31 W1`** | `@synchopate`, `@MR1KRAKEN` ([PR #27](https://github.com/synchopate/llama-modchip/pull/27)) |
| **`[Open]` Turin / Granite Rapids / Graviton4** | `16–192C` | `8–12 Ch` | Open Slot | `Qwen3.8` / `DS-V4 284B` | `RouteCrack 2.0` | **[Submit Run](https://github.com/synchopate/llama-modchip/issues/new?template=cpu_benchmark_submission.yml)** |

---

## 1. Signal Quality Highlights

| Model Family | Flagship Checkpoint | Signal Quality vs. Reference | Memory Residency |
| :--- | :--- | :--- | :--- |
| **`Qwen3.8-Flash-Next`** | `MaxQ-64GB` / `MaxQ-32GB` | `3.4325` PPL / `0.4971` KLD on 64 GB (`5.8120` PPL on 32 GB) | `48.35 <= 60 GiB` / `28.26 <= 28.5 GiB` |
| **`DeepSeek-V4-Flash 284B`** | `MaxQ-v4` (`57.99 GiB`) | `6.8592` 51-chunk PPL (`6.8471` unseen chunks `3..51`, `0.6485` KLD) | `~60.5 GiB` WS (`>= 61 GiB` free recommended) |
| **`Nemotron-3.5-30B-A3B`** | `Fractal-64` / `VQ3-64` / `MaxQ-16GB` | `6.653` / `6.761` / `7.313` `wiki-alt` PPL (`7.4400` WT2, `100/100` Gate) | `~15.0` to `17.3 GiB` |

<p align="center">
  <a href="https://huggingface.co/Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF">
    <img src="https://huggingface.co/Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF/resolve/main/assets/monza_rs_v3_cover.png" alt="Inkling-2-Mini Monza-RS v3: 52 GB to 15 GB Standard GGUF and 2.4x CPU Prefill" width="380" />
  </a>
</p>

---

## 2. `v4.2.0` 0-GPU CPU-RAM MoE Cache on `DeepSeek-V4.1-Flash-1214` (`763.2B`)

Measured on `213.45 GiB` on-disk shards, `16C Zen 5`, `0 GPU`, `0 B` Swap ([`dsv41_763b_cpu_moe_cache_v42.json`](../benchmarks/results/dsv41_763b_cpu_moe_cache_v42.json)):

| Configuration (`classlru` + `O_DIRECT`) | Cache Cap | Peak `VmHWM` | Warm `T3` Decode | `3s` Peak | Hit Rate (`3t` / `5t`) | `3-Turn` NVMe Read & Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain `N=1` Baseline (`no spec`) | `56,000 MiB` | `72.96 GiB` | `5.60 tok/s` | `5.76 tok/s` | `92.90%` | `1.5s` boot, `2.45 tok/s` cold `T1`, `10.08` pp |
| **`v4.2.0` `RouteCrack 2.0` + `SF1Bit` (`0 MiB` drafter)** | **`56,000 MiB`** | **`61.57 GiB`** (`60.32` 3t) | **`5.87 tok/s`** | **`6.88 tok/s`** | **`94.30%` / `95.51%`** | **`69.04 GiB`** (`-27.1%` vs DSpark), `2.52s` boot, `10.18` pp |
| **`v4.2.0` `DSpark` + target `SF1Bit`** | **`46,000 MiB`** | **`59.08 GiB`** (`58.98` pp) | **`6.44 tok/s`** | **`8.16 tok/s`** | **`92.51%`** | `94.67 GiB` read, `54.0%` accept, **`3/3` bit-exact `SHA-256`** |

---

## 3. `RouteCrack 2.0` (`v3.1.1`) 4-Workload Head-to-Head (`16C Zen 5`, `0 GPU`, `T=0`)

| Flagship Model Family | Pure `N=1` (`none`) | `v3.0` Default | **`RouteCrack 2.0` (`routecrack2`)** | `W1` / `W2` / `W3` / `W4` (`tok/s`) | Accept (`Mean Len`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.8-MaxQ-64GB`** ([`JSON`](../benchmarks/results/qwen38_routecrack2_v31.json)) | `8.67` | `13.94` | **`15.34`** (`+77.0%`) | **`21.38` / `17.38` / `12.63` / `12.78`** | **`79.95%`** (`3.66`) |
| **`DeepSeek-V4 MaxQ-v4`** ([`JSON`](../benchmarks/results/dsv4_routecrack2_v31.json)) | `6.80` | `7.73` | **`7.79`** (`+14.5%`) | **`12.31` / `7.55` / `6.74` / `6.49`** | **`85.92%`** (`2.97`) |
| **`Nemotron-3.5-30B (MXFP4 ref)`** ([`JSON`](../benchmarks/results/nemotron_routecrack2_v31.json)) | `22.60` | `27.13` | **`28.20`** (`+24.8%`) | **`42.18` / `28.83` / `22.97` / `24.72`** | **`78.59%`** (`3.35`) |

**Cold-cache `n=3` Cgroup v2 (`Swap=0`, parent host `drop_caches=3`):**
- `Qwen3.8-MaxQ-64GB` (`60G` cap, `pgsteal=0`): **`8.78 ± 0.02` `N=1`** vs **`15.64 ± 0.05 agg / 22.00 W1`** (`48.35 GiB`)
- `Qwen3.8-MaxQ-32GB` (`28.5G` cap, `pgsteal=0`): **`10.00 ± 0.01` `N=1`** vs **`14.58 ± 0.32 agg / 15.31 W1`** (`28.26 GiB`)
- `Nemotron MaxQ-16GB` (`15G` cap): **`22.64 ± 0.03` `N=1`** (`0.22 GiB` refault; `RC2` `26.28 ± 0.19` page-cache reclaim)
- `DeepSeek-V4 MaxQ-v4` (`60G` cap): **`7.68 ± 0.01` `N=1`** / **`8.88 ± 0.25` `RC2`** via parent host page-cache reclaim (`>= 61 GiB` free needed on bare metal)

---

## 4. `v4.1.0` `SF1Bit-OCB` / `SLIM_TRUNK` & `v4.0.0` Physical Weight Elimination

Raw JSON logs: [`v410_l3_ocb_slim_trunk.json`](../benchmarks/results/v410_l3_ocb_slim_trunk.json) · [`v400_ddr5_weight_elimination.json`](../benchmarks/results/v400_ddr5_weight_elimination.json)

| Workload / Model | Arm / Configuration | Verified Metrics | Notes |
| :--- | :--- | :--- | :--- |
| **`GLM-5.3-Flash 194.2B`** | `v4.1.0` `MODCHIP_SLIM_TRUNK=0` (Default) | **`9.01 tok/s`** `5p` / **`9.88 tok/s`** `wTG` | `-68.9%` `MAJFLT`, `0 B` swap |
| **`GLM-5.3-Flash 194.2B`** | `v4.1.0` `MODCHIP_SLIM_TRUNK=1` (Opt-in `IQ4_NL`) | **`12.09 tok/s`** `2w` / **`208.06 s`** wall | Lossy `-9.1%` wall (`1,727` vs `1,780` tok) |
| **`GLM-5.3-Flash 194.2B`** | `v4.1.0` `MODCHIP_SLIM_TRUNK=2` (Opt-in `Q5_K`) | **`9.98 tok/s`** `wTG` / **`12.83 tok/s`** `W2` | `77.6%` MTP acc, `7/7 PASS` |
| **`GLM-5.3-Flash 194.2B`** | `v4.0.0` `Smart-L3` `n_max=8` | **`9.41 tok/s`** `wTG` / **`11.43 tok/s`** `2w` | `-10.0s` wall vs `v3.5.0` `n_max=5` |
| **`Nemotron-24B REAP96`** | `v4.0.0` Untouched vs `Slim-V4` + `--sparse-relu2 full` + `SF1Bit` | **`25.47 tok/s`** (`+46.0%` orig) / **`33.73 tok/s`** (`+93.3%` `Slim-V4`) | Stock baseline `17.45 tok/s`, `0 B` swap |
| **`Qwen4-35B-A3B Q8-Smart`** | `v4.0.0` `Smart-L3` `n_max=8` | **`25.95 tok/s`** `wTG` / **`33.77 tok/s`** `2w` | `56/56 PASS`, `0.08%` drift |

---

## 5. `Qwen4-35B-A3B` (`v3.3.0` to `v3.5.0`) & `Inkling-2-Mini Monza-RS v3` (`v3.2.1` to `v3.2.2`)

- **`Qwen4-35B-A3B`** ([`v3.3 JSON`](../benchmarks/results/qwen4_35b_modchip_v33.json) · [`v3.4 JSON`](../benchmarks/results/qwen4_35b_modchip_v34.json) · [`v3.5 JSON`](../benchmarks/results/qwen4_glm53_sf1bit_v35.json)): Zero-config `hc_* -> Q8_0` + `dsv4_hc_pre/post` lifts `pp512` from **`186.78`** to **`239.10 tok/s`** (`+28.0%`) and MMLU-300 to **`84.67%`**; `SealKV k2v2 + RC2` hits **`24.75 tok/s`** on `10,477`-tok NIAH (`PASS`), while `engram-MXFP4` hits **`85.67%`** MMLU-300 (`6.1176` WT2 PPL). Native `--loop-adapter` (`T=3`, `8,488` prompt tokens) runs at **`15.28 tok/s`** in **`11.74 GiB`** RSS, `--mtp-vocab-trim 65536` reaches **`17.90 tok/s`** (`+8.0%`), and `--sf1bit-lmhead both` drives `MaxQ-16GB` to **`44.02 tok/s`** (`+49.0%`; **`46.74 tok/s`** 5-probe `SealKV k4v2`; **`38.01 tok/s`** portable `AVX2` with `0 %zmm`), `Q8-Smart` to **`23.29 tok/s`**, and `GLM-5.3 194B` to **`8.07 tok/s`**.
- **`Inkling-2-Mini Monza-RS v3`** ([`Fuse JSON`](../benchmarks/results/inkling2_monza_v3_fuse_zen5_v321.json) · [`LoopCD JSON`](../benchmarks/results/inkling2_monza_v3_loopcd_v322.json)): Same-binary AVX-512 fusion + 16x8 VNNI GEMM lifts `pp512 / tg128` from **`92.98` / `10.40`** to **`227.43` / `13.29 tok/s`** (`13.87` at `-t 8` pinned); opt-in Apple `LoopCD` (`MODCHIP_LOOPCD_MODE=adaptive`) lifts 563 blind MC tasks from **`68.21%`** to **`71.58%`** (`p=0.0271`, vs **`62.88%`** negative-omega placebo `p=1.17e-5`) and the 60-task generation gate from **`91.67%`** to **`93.33%`** (`+1/-0` zero regressions), plus `93.0%` vs `78.0%` on `Italian Enterprise 200` (`4K` budget) and `79.7%` vs `74.9%` on `IFEval Strict 541`.

---

## 6. Historical `v3.0` Baseline & `/dev/shm` Hybrid State Restore (`19 to 38.5 ms`)

On `16` Zen 5 cores (`RC_TABLES_DIR=/nonexistent`, `--repack` ON): `Qwen3.8 MaxQ-64GB` `v3.0 draft-mtp` reaches `71.97 pp512 / 12.66 tg128` (`93.00%` accept, `45.08 GiB`), and `MaxQ-32GB` reaches `74.55 pp512 / 11.45 tg128` (`26.91 GiB`). Saving and restoring a 512-token `Qwen3.8` hybrid state (`233.14 MiB`) from `/dev/shm` completes in **`38.49 ms` avg (`19 ms` with `--ctx-checkpoints 0`)** vs `6.18s` cold prefill. Both modes are superseded by `RouteCrack 2.0` (`--spec-type routecrack2`) above.
