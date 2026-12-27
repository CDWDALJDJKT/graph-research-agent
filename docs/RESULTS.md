# Experimental Results — `graph-research-agent`

## 1. BrowseComp-Plus Full 830-Question Benchmark (2-Seed Means: 42 & 43)

All methods use identical `Qwen3.5-4B` backbone, `AgentIR-4B` retriever (`100,195` docs), `<= 6` search limit, and offline `Qwen3-32B` judge.

| Method | Accuracy (830 Qs x 2 Seeds) | Delta vs Native | Delta vs Qwen-Agent SDK | Token Change vs Native | P95 Latency | Missing Answer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Observation Masking (`K=2`) | 35.90% | -6.81 pp | -4.58 pp | — | — | — |
| Observation Masking (`K=5`) | 40.30% | -2.41 pp | -0.18 pp | — | — | — |
| Enhanced Qwen-Agent SDK | 40.48% | -2.23 pp | 0.00 pp | — | — | — |
| Native ReAct | 42.71% | 0.00 pp | +2.23 pp | 0.00% | 365.0 s | 10.5% |
| **GraphResearch `joint` (Learned Router)** | **45.00%** | **+2.29 pp** | **+4.52 pp** | **-42.99%** | **83.3 s** | **0.4%** |
| **GraphResearch `raser` (Balanced)** | **45.60%** | **+2.89 pp** | **+5.12 pp** | **-41.10%** | **86.0 s** | — |
| **GraphResearch `legacy` (High-Accuracy)** | **46.33%** | **+3.61 pp** | **+5.84 pp** | **-27.23%** | **99.6 s** | — |

---

## 2. Holm-Corrected Paired Significance Tests (`graph_research/reporting/all_pairs.py`)

Paired question-level tests on `joint` (`45.00%`):
- vs **Enhanced Qwen-Agent SDK** (`40.48%`): **+4.52 pp**, Holm-corrected **`p = 0.0045`**, Token **`-34.47%`**.
- vs **Observation Masking `K=5`** (`40.30%`): **+4.70 pp**, Holm-corrected **`p = 0.0036`**.
- vs **Observation Masking `K=2`** (`35.90%`): **+9.10 pp**, Holm-corrected **`p = 0.0007`**.

---

## 3. Verification Net-Fix Decomposition & 2-Factor Graph Ablation

- **Blind verification net gain (`raser`)**: `66` wrong drafts corrected vs `19` correct drafts harmed = **+42 net fixes** (strictly isolating verification from draft anchoring).
- **Controlled 2-factor ablation (V2, same 4B + AgentIR + 6 searches)**:
  - Dynamic dependency-graph expansion main effect on accuracy: **+3.80 pp** (`95% CI [+1.81, +5.90]`).
  - Gold evidence document recall improvement: **+12.45 pp** (`31.13% -> 44.26%`).
- **Tail-latency stability**: P95 per-question wall-clock latency drops by **72.7%–77.2%** (`365.0 s -> 83.3–99.6 s`) while reducing missing-answer failures from `10.5%` to `0.4%`.
