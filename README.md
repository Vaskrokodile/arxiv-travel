# arXiv Travel

> Send AI research agents back to the exact **day before a landmark arXiv paper was submitted** — with strictly pre-cutoff arXiv literature, empirical ablation & scaling-law tools, parallel hypothesis Tree-Search, AES-256-GCM sealed Reverse-Engineering Vaults, and both in-browser WebGPU and local NVIDIA CUDA (PyTorch / PEFT / TRL) training.

Built as a companion scientific discovery sandbox to [Epochal Math](https://github.com/Vaskrokodile/epochal-math), inspired by [Epochal](https://epochal.com/).

## Key Features

### 1. Temporal arXiv Isolation & Live Paper Importer
- **8 Landmark arXiv Missions (2013–2023)**:
  - *Auto-Encoding Variational Bayes* (`arXiv:1312.6114`, cutoff `2013-12-19`)
  - *Generative Adversarial Nets* (`arXiv:1406.2661`, cutoff `2014-06-09`)
  - *Deep Residual Learning (ResNet)* (`arXiv:1512.03385`, cutoff `2015-12-09`)
  - *Attention Is All You Need* (`arXiv:1706.03762`, cutoff `2017-06-11`)
  - *Denoising Diffusion Probabilistic Models (DDPM)* (`arXiv:2006.11239`, cutoff `2020-06-18`)
  - *LoRA: Low-Rank Adaptation of LLMs* (`arXiv:2106.09685`, cutoff `2021-06-16`)
  - *FlashAttention: IO-Aware Exact Attention* (`arXiv:2205.14135`, cutoff `2022-05-26`)
  - *Direct Preference Optimization (DPO)* (`arXiv:2305.18290`, cutoff `2023-05-28`)
- **Import Any Live arXiv Paper by ID (`POST /api/missions/import-arxiv`)**: Fetches real metadata from `export.arxiv.org`, sets `cutoffDate = submittedDate - 1 day`, indexes strictly pre-cutoff prior arXiv preprints (`submittedDate:[* TO cutoff]`), and seals the paper in an AES-256-GCM vault on demand.
- **Anti-Memorization Iso-Morph Mode**: Disguises paper domains and terminology so models cannot parrot paper titles from pretraining.
- **5-Probe Temporal Integrity Red-Team Audit (`GET /api/missions/:id/red-team`)**: Actively tests search injection, future `YYMM` arXiv ID fetch, anachronistic citation submission, vault gating, and colleague leakage (`5/5 BLOCKED · 0 LEAKS`).

### 2. Autonomous Scientific Discovery Harness & 10 Lab Tools
- **Parallel 3-Branch Hypothesis Tree-Search (`tree-search`)**: Spawns competing branches (*Incremental Baseline*, *Literature + Scaling Law Probe*, *Analytical Breakthrough*), automatically falsifies and prunes naive baselines into SQLite (`harvested_rollouts`) as **on-policy DPO negatives**, and unlocks the vault on deterministic verification.
- **10 Era-Locked Research Tools**: `search_arxiv` (SQLite FTS5 + optional live pre-cutoff arXiv API), `fetch_preprint`, `run_ablation`, `derive_formula` (AST-sandboxed `mathjs`), `check_scaling_law`, `falsify_hypothesis`, `lab_notebook` (stateful per-session variables), `email_colleague`, `test_submission`, and `submit_breakthrough`.
- **Step-Level Session Forking (`POST /api/sessions/:id/fork`)**: Click `Fork@k` on any tool trace step to branch a new research trajectory from step $k$.
- **Native Multi-Provider LLM Adapter**: First-class `OpenAI / DeepSeek / OpenRouter`, `Anthropic` (Messages API + thinking blocks), `Google Gemini`, and `Ollama` local models with context compaction and configurable turn budgets.

### 3. Cryptographically Sealed Reverse-Engineering Vaults
- Every paper's full reverse-engineered derivation stays **AES-256-GCM encrypted server-side** behind **HTTP `423 Locked`** (exposing only a SHA-256 commitment hash) until deterministic mathematical equivalence across randomized test grids + zero temporal leaks pass.
- Once unlocked, reveals:
  - **Cognitive Leap Analysis & Step-by-Step KaTeX Derivation**.
  - **Why Contemporary Baselines Failed** (structured directly into DPO preference pairs).
  - **Interactive Paper Breakthrough Lab**: Live numerical simulators (Scaled Dot-Product Softmax Saturation Explorer, ResNet Depth-$L$ Gradient Highway, FlashAttention SRAM vs HBM IO Tiling, LoRA Rank-$r$ Compression, DDPM Variance Preservation, DPO $\beta$-Margin Explorer, VAE KL, GAN Nash Equilibrium).
  - **Causal Idea Lineage DAG with Agent Alignment % & Counterfactual Paper Ablation**.

### 4. Dual-Compute Training Studio (Browser WebGPU + Local NVIDIA CUDA PyTorch)
- **Browser WebGPU Engine**: 16×16 shared-memory tiled WGSL compute shader + `512³` GPU GFLOP/s benchmark, Prompt-Masked SFT + **Exact Bradley-Terry DPO with frozen reference policy $\pi_{\text{ref}}$**, Chronological Past-to-Future Transfer Eval, Token-Probability & Attention-Head Inspector, IndexedDB checkpoints, and `SFT .jsonl` / `DPO .jsonl` export.
- **Local NVIDIA CUDA PyTorch Bridge (`trainer-cuda/train_cuda.py`)**: Auto-detects local NVIDIA GPUs (`/api/cuda/status`), streams real GPU **SFT**, **Exact DPO**, and **GRPO** training jobs (`/api/cuda/train`) using `arxiv-local-cuda` (2M-param CUDA Transformer + LoRA, zero download) or HuggingFace PEFT LoRA models (`SmolLM2-135M`, `Qwen2.5-0.5B`, `Qwen2.5-Math-1.5B`, `DeepSeek-R1-Distill-Qwen-1.5B`).

---

## Architecture

```
arxiv-travel/
├── shared/types.ts                  # Shared strict TypeScript contracts
├── server/                          # Fastify + Zod + Node 24 node:sqlite FTS5 + AST-sandboxed mathjs
│   ├── src/data/                    # 8 curated arXiv missions & server-only sealed vaults
│   ├── src/engine/                  # Live arXiv importer, temporal guard, verifier, research tools, Tree-Search, providers, CUDA bridge
│   ├── src/bench.ts                 # Headless 8-paper benchmark CLI (`npm run bench`)
│   ├── src/mcp.ts                   # Standalone MCP stdio server (`npm run mcp`)
│   └── src/tests/                   # Temporal guard, 8-paper verifier, 423->200 vault & Fork@k tests
├── trainer-cuda/                    # Local NVIDIA CUDA PyTorch / PEFT / TRL trainer
│   └── train_cuda.py                # Prompt-Masked SFT, Exact DPO (frozen ref), and GRPO runner
└── web/                             # React 19 + Vite + Tailwind CSS v4 + KaTeX + WebGPU WGSL
    ├── src/webgpu/                  # 16×16 tiled WGSL benchmark, Prompt-Masked SFT + Exact DPO trainer, IndexedDB
    ├── src/components/              # arXiv Catalog, Live Importer Modal, Mission Workspace, Paper Simulators, Lineage DAG, Dual-Compute Studio
    └── src/tests/                   # Tokenizer, Exact DPO convergence, and checkpoint round-trip tests
```

## Quick Start

Requires **Node.js 24+** (built-in `node:sqlite`). Optional local CUDA training auto-detects Python 3.10+ with PyTorch CUDA.

```bash
npm install
cp .env.example .env
npm run dev
```

- **Web UI**: `http://127.0.0.1:5175`
- **API Server**: `http://127.0.0.1:4200`
- **Headless 8-Paper Benchmark CLI**: `npm run bench`
- **Standalone MCP Server (stdio)**: `npm run mcp`

## Verification

```bash
npm run typecheck
npm run test
npm run build
npm run bench
```

## License

MIT
