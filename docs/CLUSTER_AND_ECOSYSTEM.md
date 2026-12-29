# Multi-Node LAN Cluster, Darwin Track & Ecosystem

> **Back to:** [Main Overview (`README.md`)](../README.md) · [Multi-Node Cluster Guide (`docs/MULTI_NODE_CLUSTER.md`)](MULTI_NODE_CLUSTER.md) · [Models & Tiers (`docs/MODELS_AND_TIERS.md`)](MODELS_AND_TIERS.md)

---

## 1. Multi-Node LAN RAM Pooling (`./modchip cluster`)

Pool system RAM across two or more everyday Linux or Mac machines over standard LAN Ethernet using the hardened multi-node RPC patch ([`patches/modchip-rpc-cluster.patch`](../patches/modchip-rpc-cluster.patch), rebased onto `llama.cpp @ b13449`). See the complete setup and networking guide in [`docs/MULTI_NODE_CLUSTER.md`](MULTI_NODE_CLUSTER.md).

---

## 2. Companion Research: Darwin Continual Learning

Post-deployment continual learning on local CPUs by Paolo Colombo:

- **Public OOD-454 Scorecard:** [synchopate/darwin-ood454-scorecard](https://github.com/synchopate/darwin-ood454-scorecard)
- **Drop-In Frozen Release:** [Darwin Reverse Engineering (Frozen)](https://huggingface.co/Synchopate/Darwin-Reverse-Engineering-Frozen-GGUF) (`18.20 GiB`, 100% standard GGUF, `0` runtime hooks, `36/36` General, `15/21` OOD-454 discordant, `12/21` Pass 1)
- **Interactive Notebook:** [Working Google Colab Notebook](https://colab.research.google.com/github/synchopate/llama-modchip/blob/main/notebooks/darwin_re_frozen_colab.ipynb)

---

## 3. Ecosystem, Community Coverage & Acknowledgments

- **Ecosystem Integrations:** [`Andyyyy64/whichllm`](https://github.com/Andyyyy64/whichllm) ([#308](https://github.com/Andyyyy64/whichllm/pull/308)) and [`aiko-sudo/LoGPT`](https://github.com/aiko-sudo/LoGPT).
- **Community Coverage:** Hacker News discussion ([50411961](https://news.ycombinator.com/item?id=50411961)), video explainers by [Alex Hitt](https://www.youtube.com/watch?v=xYkTbpmQkfA), [AgenticEngineering](https://www.youtube.com/watch?v=UElMOYuJN50), and [Weights Unlocked](https://www.youtube.com/shorts/p-niaZ33UUs), and articles on [ExplainX](https://explainx.ai/blog/llama-modchip-64gb-cpu-deepseek-fractal-gguf-inference-guide-2026), [Tech Bytes](https://techbytes.app/posts/llama-modchip-284b-deepseek-on-64gb-ram-no-gpu/), and [`dr-data/aigc-weekly`](https://github.com/dr-data/aigc-weekly/issues/20).
- **Models, Research & Contributors:** Baidu (`baidu/Unlimited-SVG`), Thinking Machines Lab (`thinkingmachines/Inkling-2-Mini`), Qwen Team (`Qwen/Qwen3.8-Flash-Next`), DeepSeek AI (`deepseek-ai/DeepSeek-V4-Flash-0731`), NVIDIA (`NVIDIA-Nemotron-3.5-30B-A3B`), `ggml-org/llama.cpp`, `@antirez`, `AtomicChat/dsv4-eval-artifacts`, `@sliderforthewin`, `@HanaLLM`, `@abdelkareemkobo`, and contributors `@notactuallytreyanastasio`, `@austindixson`, `@PStarH`, `@MR1KRAKEN`, `@jarorosFork`, `@pedrosousabarreto`, `@aifartist`, `@kevinblo`, `@khairullinr`, `@jbeckman1974`, `@Joesepf`, `@xma`, `@clarkshaeffer`, `@MarlinMr`, `@aldonation-gif`, `@gerchik`, `@AdamKlob`, `@nadams`, `@zolxcore`, `@arch-btw`, `@alexander-jung`, `@germanpsycho`, `@armadillu`, `@mkesper`, `@JamesStallings`, `@ELO-I`, `@Mammux`, and `@lawsochi`.
