# Supported Models, RAM Tiers & Direct Binary Launch (`v4.2.0`)

> **Back to:** [Main Overview (`README.md`)](../README.md) · [Benchmarks & Full Leaderboard (`docs/BENCHMARKS.md`)](BENCHMARKS.md) · [What Is New (`docs/WHATS_NEW.md`)](WHATS_NEW.md) · [Hardware Matrix (`docs/HARDWARE_OPTIMIZATIONS.md`)](HARDWARE_OPTIMIZATIONS.md) · [Benchmark Methodology (`docs/BENCHMARK_METHODOLOGY.md`)](BENCHMARK_METHODOLOGY.md)

---

## 1. Full Model & RAM Tier Matrix

Each row targets a specific host memory tier at `32K` context with `0 B` swap on a 16-core AMD Zen 5 CPU. Full methodology, lossiness trade-offs, and cold-cache cgroup measurements are documented in [`docs/BENCHMARK_METHODOLOGY.md`](BENCHMARK_METHODOLOGY.md).

| RAM Tier | Model & Preset | Disk Size | Peak Memory | Zen 5 CPU Speed | Format & Runtime |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **64 GB** *(NVMe Cache)* | **`DeepSeek-V4.1-Flash-1214` (`763.2B`)** | `213.45 GiB` (9 shards) | `59.08` to `61.57 GiB` (`0 B` swap) | `5.87` RC2 / `6.44` DSpark (`8.16` peak) | Standard GGUF with `--moe-cache-cpu-mib` + `O_DIRECT` |
| **64 GB** | **[`Qwen3.8-MaxQ-64GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-GGUF)** | `53.99 GiB` | `48.35 GiB` (`<= 60` cap) | `15.64` avg / `22.00` code tok/s | Standard GGUF with zero-copy repacking |
| **64 GB** | **[`DeepSeek-V4-MaxQ-v4`](https://huggingface.co/Synchopate/DeepSeek-V4-Flash-0731-MaxQ-v4-64GB-CPU-GGUF)** | `57.99 GiB` | `~60.5 GiB` working set | `7.79` avg / `12.31` code tok/s | Standard types; needs `modchip` bias loader |
| **32 GB** | **[`Qwen3.8-MaxQ-32GB`](https://huggingface.co/Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF)** | `35.71 GiB` (lazy PLE) | `28.26 GiB` (`<= 28.5` cap) | `14.58` avg / `15.31` code tok/s | NVMe `mmap` PLE with `modchip` bias loader |
| **16 GB** | **[`Nemotron-30B-MaxQ-16GB`](https://huggingface.co/Synchopate/NVIDIA-Nemotron-3.5-30B-A3B-MaxQ-16GB-GGUF)** / `VQ3-64` | `13.30` to `14.36 GiB` | `~15.0` to `17.3 GiB` | `22.64` base / `28.20` speculative | `MaxQ-16GB` standard GGUF; `VQ3-64` uses slot `45` |
| **16–32 GB** | **[`Inkling-2-Mini Monza-RS v3`](https://huggingface.co/Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF)** | `14.34 GiB` | Fits `24 GB` Mac / `32 GB` PC | `227.4` prefill / `13.87` decode | Standard GGUF; Apache 2.0 (`--preset monza`) |
| **24–32 GB** | **[`Darwin Reverse Engineering (Frozen)`](https://huggingface.co/Synchopate/Darwin-Reverse-Engineering-Frozen-GGUF)** | `18.20 GiB` | Fits `24–32 GB` CPU / Mac | `133.8` prefill / `11–12` agg (`-np 2`) | 100% Standard GGUF (`0` hooks; `36/36` Gen, `15/21` OOD-454 discordant, `12/21` Pass 1; [Colab notebook](https://colab.research.google.com/github/synchopate/llama-modchip/blob/main/notebooks/darwin_re_frozen_colab.ipynb)) |
| **24–64 GB** | **[`Synchopate-Qwen4-35B-A3B`](https://huggingface.co/Synchopate/Qwen4-35B-A3B-MaxQ-GGUF)** | `16.3` to `49.1 GB` | `18.52` to `38.49 GiB` | `17.06` to `28.25` tok/s (`44.0` SF1Bit) | Standard GGUF (`Q8-Smart`, `AllInOne`, `SignedQ2_0`) |
| **8 GB+** | **[`baidu/Unlimited-SVG MaxQ`](https://huggingface.co/Synchopate/Unlimited-SVG-GGUF)** | `2.22 GiB` + vision | `4.83` to `5.58 GiB` | `85.0` to `100.3` tok/s | Standard GGUF; MIT (`--preset unlimited-svg`) |

---

## 2. Alternative Install (Commit-Pinned Script)

On a clean Linux machine without cloning manually, run the commit-pinned bootstrap below (or set `MODCHIP_BOOTSTRAP_COMMIT=<40-hex>` to pin an exact commit). It requires `git` by default unless `MODCHIP_ALLOW_UNVERIFIED_TAR=1` is exported:

```bash
curl -fsSL https://raw.githubusercontent.com/synchopate/llama-modchip/a27c5638afa6c51eb00df795d71406c7fca702ca/install.sh | MODCHIP_BOOTSTRAP_COMMIT=a27c5638afa6c51eb00df795d71406c7fca702ca bash
```

2-second hardware readiness check (zero model download):

```bash
curl -sL https://raw.githubusercontent.com/synchopate/llama-modchip/v4.2.0/scripts/check_cpu_readiness.py | python3
```

---

## 3. Direct Portable Binary Launch (`v4.2.0` Linux `x86_64`)

```bash
BIN_ISA=$(grep -q "avx512f" /proc/cpuinfo && grep -Eq "avx512_?vbmi" /proc/cpuinfo && grep -Eq "avx512_?vnni" /proc/cpuinfo && echo "avx512" || echo "avx2")
curl -fLO "https://github.com/synchopate/llama-modchip/releases/download/v4.2.0/llama-server-modchip-linux-x86_64-${BIN_ISA}"
curl -fLO "https://github.com/synchopate/llama-modchip/releases/download/v4.2.0/SHA256SUMS"
sha256sum -c SHA256SUMS --ignore-missing && chmod +x "llama-server-modchip-linux-x86_64-${BIN_ISA}"

N_CORES=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
THREADS=$(( N_CORES > 1 ? N_CORES - 1 : 1 ))

# 64 GB Tier (0-GPU CPU-RAM MoE Cache): DeepSeek-V4.1-Flash-1214 763.2B (213.45 GiB on disk -> < 64 GiB RAM)
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./DeepSeek-V4.1-Flash-1214-00001-of-00009.gguf \
  --moe-cache-cpu-mib 56000 --spec-type routecrack2 --sf1bit-lmhead both \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --jinja \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --port 8080

# 64 GB Tier: Qwen3.8-Flash-Next-MaxQ-64GB
hf download Synchopate/Qwen3.8-Flash-Next-MaxQ-64GB-GGUF --include "Qwen3.8-Flash-Next-MaxQ-64GB-*.gguf" --local-dir ./qwen38-64gb
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./qwen38-64gb/Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --spec-type routecrack2 --jinja \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --slot-save-path /dev/shm --port 8080

# 32 GB Tier: Qwen3.8-Flash-Next-MaxQ-32GB (requires anti-repetition sampling flags at 1.63 bpw)
hf download Synchopate/Qwen3.8-Flash-Next-MaxQ-32GB-GGUF --include "Qwen3.8-Flash-Next-MaxQ-32GB-*.gguf" --local-dir ./qwen38-32gb
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./qwen38-32gb/Qwen3.8-Flash-Next-MaxQ-32GB-00001-of-00002.gguf \
  -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 --spec-type routecrack2 --jinja --ctx-checkpoints 0 \
  --temp 0.6 --top-p 0.95 --top-k 20 --presence-penalty 0.2 --repeat-penalty 1.05 \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --slot-save-path /dev/shm --port 8080

# Looped-MoE: Inkling-2-Mini Monza-RS v3 (add MODCHIP_LOOPCD_MODE=adaptive for opt-in LoopCD)
hf download Synchopate/Inkling-2-Mini-Monza-RS-v3-GGUF Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf --local-dir .
env RC_TABLES_DIR=/nonexistent "./llama-server-modchip-linux-x86_64-${BIN_ISA}" \
  -m ./Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf \
  -c 32768 -fa on -ctk f16 -ctv f16 --spec-type routecrack2 --jinja \
  --no-reasoning-preserve --reasoning-budget -1 \
  --temp 0.6 --top-p 0.95 --top-k 50 --repeat-penalty 1.03 --repeat-last-n 64 \
  --dry-multiplier 0.4 --dry-base 1.75 --dry-allowed-length 10 \
  -t "$THREADS" -tb "$THREADS" --poll 0 --poll-batch 0 --port 8080
```

`./modchip` configures these defaults automatically: `-t $((N_CORES - 1)) --poll 0 --poll-batch 0` avoids thread-pool barrier convoys, `RC_TABLES_DIR=/nonexistent` isolates non-Nemotron vocabularies, default `--repack` stays enabled without `RssAnon` bloat, and `max_tokens >= 16384` (on `Qwen3.8`) or `>= 4096` (on `Nemotron`) gives `<think>` blocks room to finish.

---

## 4. Pinned Fleet GGUF, Binary & Patch `SHA-256` Checksums (`./modchip checksums`)

```text
# 32 GB & 64 GB Tiers: Qwen3.8-Flash-Next-MaxQ
f2b8bc79acb4b4d79033acd91c9c360ba96da92cd5841512befc450e15f4786f  Qwen3.8-Flash-Next-MaxQ-64GB-00001-of-00002.gguf (46,449,692,736 B)
06cb65f9cf6e510cd16500ca1719701a0ffa13dcaa4c4d0cc135e4f2071a8b4d  Qwen3.8-Flash-Next-MaxQ-32GB-00001-of-00002.gguf (26,821,627,808 B)
86b79714867743ddf5911ee7dff2717ae275f870551d86469cbdbf026c6b552e  Qwen3.8-Flash-Next-MaxQ-{64GB,32GB}-00002-of-00002.gguf (11,520,055,616 B)
ef2af1d6aa8a22740c7252bc7ce40c5c2f1249aa8d9c8499a4d4572c3cfdf9df  mmproj-Qwen3.8-Flash-Next-BF16.gguf (907,542,880 B)

# 64 GB Tier: DeepSeek-V4-Flash-0731-MaxQ-v4 (284B)
6112e887b21d1fdf7b7196232b528698a6ec2d5a59760a040cb4231f8e8d691b  DeepSeek-V4-Flash-0731-MaxQ-v4-00001-of-00003.gguf (5,258,336 B)
5d85c740992b70395da5c3e4a856b3fad6ef725271722c8d837b35befe28330d  DeepSeek-V4-Flash-0731-MaxQ-v4-00002-of-00003.gguf (35,543,586,816 B)
a8654d4d5fedf748d6f2b6404a8b7f9e19435a8aa8e2bb97ce9a66bc012c0f3a  DeepSeek-V4-Flash-0731-MaxQ-v4-00003-of-00003.gguf (26,721,192,096 B)

# 16 GB Tier: NVIDIA-Nemotron-3.5-30B-A3B
26b884d70a52046a7198c4e01cac397af8bf44584b04cdcf59f896145587db67  NVIDIA-Nemotron-3.5-30B-A3B-MaxQ-16GB.gguf (14,382,336,640 B · 100% std ggml)
04a460cdd831002d80b2f47ec5d70e7a92227abcf0a57f31ad73fe0bd50e711f  NVIDIA-Nemotron-3.5-30B-A3B-VQ3-64.gguf (14,282,559,040 B · types 44/45)
3a3a09eac29b5906397ca6a93d2ff0f566fca0bdd365294d067aeb5d0ebf4a1b  NVIDIA-Nemotron-3.5-30B-A3B-Fractal-64.gguf (15,420,034,624 B · type 44)

# Looped-MoE Reasoning: Inkling-2-Mini Monza-RS v3 & Darwin Reverse Engineering (Frozen) (Apache 2.0)
5f1df36927b56d761ede5359c1212d8443cee8330269062c0a0a3c96ed616038  Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf (15,398,405,888 B · 100% std ggml)
2053c652f7a730eda46de88649a4024941fbe3b67c8f9bdc102a0b0c459f7767  Darwin-Reverse-Engineering-Frozen.gguf (19,538,982,272 B · 100% std ggml, 0 hooks)

# Synchopate Qwen4-35B-A3B Lineup (Live Post-Dec-7 MTP Update: AllInOne, Modular, --ple Engrams, Vision mmproj)
394541f95be770527871c91d8b4a802410bfccd8c93671a759abc966fab35ad3  Synchopate-Qwen4-35B-A3B-Q8-Smart-AllInOne.gguf
0fb8bad1c17f3322a0fa6a242362745c990e64f5ff33f28ccc3ba14d19e1ad1b  Synchopate-Qwen4-35B-A3B-MaxQ-32GB-AllInOne.gguf
326ce5afd45b915cf37eefaf33e11306c1e471016ad487aaf1c0af2c5a3240d4  Synchopate-Qwen4-35B-A3B-MaxQ-16GB-AllInOne.gguf
c47457ba8a833a73144cb2c31487dc3d341767e9a8ce462cd1fca08db11f3712  Synchopate-Qwen4-35B-A3B-Q8-Smart.gguf
503b12b9a533f553affa849a8a67a3317c8626a5830bf71c5a43dac06c1db203  Synchopate-Qwen4-35B-A3B-MaxQ-32GB.gguf
dba0a61e2f5e0be12d34e96c5ae4fb4efa4a8c702d7e3ca123883d1a8e94aa34  Synchopate-Qwen4-35B-A3B-MaxQ-24GB.gguf
7133c54aaa719c9fc78ea48532731f9829e5db59cbb06d9652c9395341c0039f  Synchopate-Qwen4-35B-A3B-MaxQ-16GB.gguf
c65d0bb9b001af02722ead451f773f3ecb3ac1a6c04270e73b6bfd6b52602485  Qwen4-35B-A3B-engram-MXFP4.gguf (10,880,243,904 B · 10.880 GB · 100% stock ggml)
aebbd964d320f07fa580e8aaca1707d7820387448a54c57a5dc2b8413c8e2aeb  Qwen4-35B-A3B-engram-VQ3_64.gguf (7,680,172,224 B · 7.680 GB · type 45)
e51a7ae9861c811807b1996031257c8570d8cfb0f8e67f44c9e5f011c358b399  Qwen4-35B-A3B-engram-SignedQ2_0.gguf (5,760,129,216 B · 5.760 GB · 100% stock ggml)
2c40d25d188dcfab1a27454baeaa716d981a113442946fb2f0b42b7be990fe30  mmproj-Qwen4-35B-A3B-BF16.gguf
26f06fa479f5e279f9f7451e5698766f96a4bbb36f86b7bf0ed330b3a47bad6f  mmproj-Qwen4-35B-A3B-F16.gguf

# Portable llama-modchip v4.2.0 Linux x86_64 Binaries, Tarball & Patch (GLIBC <= 2.30)
9e3863eea061840b843ca96dff3b7c5a2a2fae525e72c67d0c9d97c6a2217d01  patches/llama-modchip-v4.2.0.patch
7037c09f963a510d772704ccce9c23e3613609cac515d812478f572992c13b94  llama-server-modchip-linux-x86_64-avx512
8aac427c55d86fd459eb3265480b330ad10ec9ecd57bca2b6cf7673ccf358900  llama-server-modchip-linux-x86_64-avx2 (and llama-server-modchip-linux-x86_64)
c42b5a7562310e43f38bc0da49ce717bcf9ba840980ce3aa79bb66c980633f71  llama-cli-modchip-linux-x86_64-avx512
f89d120b992baddc18b1fcd383aae3f46cdc5a82fea24b7a2c8f7888a973d8d3  llama-cli-modchip-linux-x86_64-avx2 (and llama-cli-modchip-linux-x86_64)
01d770148d4e3d016b0539b597a84256cb31844df78d7f28b928ab79ffc74f16  llama-bench-modchip-linux-x86_64-avx512
605f7a031d6cee32606530941aa18184ece69ad95440b03ba2ac1ed75af7b819  llama-bench-modchip-linux-x86_64-avx2
32fcf829e7861cbbfeae9fb9ee6bf8a6e5389a00c71e8d7ad8bb7b558822ebbf  llama-perplexity-modchip-linux-x86_64-avx512
2076fd27a27542039ee194cdc37f24d44852ba8a0dc06998831610c31e68898d  llama-perplexity-modchip-linux-x86_64-avx2
cf8a04e07ae4ae1efcb34e2bced0bc230af06ed044022f90c2247d5338874d5a  llama-quantize-modchip-linux-x86_64-avx512
c7a63c827a73c0b25856ede7e28cef4ef20674be54afb8dd1466d39327ef20e8  llama-quantize-modchip-linux-x86_64-avx2
9466b8e8ba32dda908074ff8cadd52c14e046ced798d25df6f75c4105f1acb03  llama-modchip-v4.2.0-linux-x86_64.tar.gz
```
