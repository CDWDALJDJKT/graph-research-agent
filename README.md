# GraphResearch-Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![vLLM Dual-GPU](https://img.shields.io/badge/Serving-vLLM%20%7C%20Qwen3.5--4B%20%2B%20AgentIR--4B-orange.svg)](https://github.com/vllm-project/vllm)
[![Offline Tests](https://img.shields.io/badge/Tests-unittest%20Passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Dependency-graph multi-agent deep search with **role-based context isolation**, **automatic sliding-window evidence location**, and **counterfactual net-gain routing** under strict search-budget constraints (`<= 6` searches/question).

> **Research Focus**: Long-horizon multi-hop search agents suffer from rapid context inflation, premature prefix truncation of long documents, and confirmation-biased answer revision. Deployed completely locally on two GPUs (`Qwen3.5-4B` via vLLM + `AgentIR-4B` dense retrieval over a fixed `100,195`-doc BrowseComp-Plus corpus, zero paid API cost), GraphResearch achieves **Pareto-superior accuracy, token efficiency, and tail latency** over native ReAct, enhanced Qwen-Agent SDK, and Observation Masking baselines.

---

## System Architecture

```mermaid
flowchart LR
    Q[Multi-Hop Query] --> G[Bounded Dependency-Graph Planner<br/>Parent Quotes + Unresolved Sub-Conditions<br/>Max 6 Searches / Q]
    G --> RET[AgentIR-4B Dense Retriever<br/>100,195-Doc Fixed Corpus]
    RET --> LOC[Sliding-Window Evidence Locator<br/>5x128 Preview + Up to 2x960 Deep Windows<br/>Bounded 2,560 Tool Tokens]
    LOC --> DRAFT[Isolated Local Reader -> Draft Answer]
    DRAFT --> RT{Counterfactual Net-Gain Router<br/>4-Fold Cross-Fitted Acceptance Gate<br/>Action-Specific LightGBM fix/harm/cost}
    RT -->|Accept Draft| OUT[Final Answer]
    RT -->|Blind Verify| VER[Answer-Blind Verifier<br/>Hides Draft, Audits Raw Evidence Only]
    RT -->|Extra Search| G
    VER --> ARB[Arbitration / Learned Acceptance Gate] --> OUT
```

---

## Headline Results (BrowseComp-Plus Full 830 Qs, 2-Seed Means)

All systems share the exact same frozen `Qwen3.5-4B` generator, `AgentIR-4B` retriever, `100,195`-doc corpus, `<= 6` search budget, and offline `Qwen3-32B` independent judge (2-seed `42 / 43` means):

| Operating Tier / Baseline | BCP 830 Accuracy | vs Native | vs Qwen-Agent SDK | Token Savings vs Native | P95 Latency | Missing Answer Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Observation Masking (`K=2`) | 35.90% | -6.81 pp | -4.58 pp | — | — | — |
| Observation Masking (`K=5`) | 40.30% | -2.41 pp | -0.18 pp | — | — | — |
| Enhanced Qwen-Agent SDK | 40.48% | -2.23 pp | Baseline | — | — | — |
| Native ReAct (`Qwen3.5-4B`) | 42.71% | Baseline | +2.23 pp | Baseline | 365.0 s | 10.5% |
| **Learned Net-Gain Routing (`joint`)** | **45.00%** | **+2.29 pp** | **+4.52 pp** (`p=0.0045`*) | **-42.99%** (-34.47% vs SDK) | **83.3 s (-77.2%)** | **0.4%** |
| **Balanced Quality-Cost (`raser`)** | **45.60%** | **+2.89 pp** | **+5.12 pp** | **-41.10%** | **86.0 s (-76.4%)** | — |
| **High-Accuracy Rules + Arbitration (`legacy`)** | **46.33%** | **+3.61 pp** | **+5.84 pp** | **-27.23%** | **99.6 s (-72.7%)** | — |

*\*Holm-Bonferroni corrected paired significance tests confirm `joint` significantly outperforms Enhanced Qwen-Agent SDK (`+4.52 pp`, `p=0.0045`), Observation Masking `K=5` (`+4.70 pp`, `p=0.0036`), and Observation Masking `K=2` (`+9.10 pp`, `p=0.0007`). In balanced mode (`raser`), isolated blind verification achieves **+42 net fixes** (`66` fixes vs `19` harms).*

### Controlled 2-Factor Ablation (Dynamic Graph Expansion)

Under identical `Qwen3.5-4B` + `AgentIR-4B` + 6-search budget:
- **Dynamic Dependency-Graph Expansion main effect**: **+3.80 pp** accuracy (`95% CI [+1.81, +5.90]`) and **+12.45 pp** gold evidence document recall (`31.13% -> 44.26%`).

---

## Key Engineering Highlights

1. **Bounded Dependency-Graph Search (`graph_research/graph/graph.py`, `graph_research/agent/search.py`)**:
   - Tracks explicit document versions, token spans, parent quotes, and unresolved sub-conditions to generate targeted next-hop queries rather than repeating drifted ReAct prompts.
2. **Dynamic Preview + Sliding-Window Deep Locate (`graph_research/agent/evidence.py`)**:
   - Replaces crude prefix truncation with `5 x 128`-token previews plus up to `2 x 960`-token focused sliding windows inside a strict `2,560`-token tool budget, recovering deep-body evidence buried far past document headers.
3. **Role-Based Context Isolation & Answer-Blind Verification (`graph_research/agent/`, `graph_research/reader_v3/`)**:
   - Planner, local reader, and blind verifier share one local 4B model endpoint with strictly isolated conversation states. When citations break or candidates conflict, the verifier hides the draft answer and audits raw source spans independently.
4. **Counterfactual Branching & Net-Gain Routing (`graph_research/agent/prepare.py`, `collect.py`, `fit.py`, `router.py`, `policy.py`)**:
   - Constructs `2,304` cross-dataset deduplicated (Jaccard `>= 0.80`) HotpotQA/MuSiQue training prefixes and forks each identical draft prefix into counterfactual *independent-review* and *extra-search* branches.
   - Trains a 4-fold cross-fitted acceptance gate + action-specific LightGBM (`fix` / `harm` / `cost` / `end` heads) to route dynamically by expected net utility.

---

## Repository Structure

```text
graph-research-agent/
├── docs/
│   ├── ARCHITECTURE.md
│   └── RESULTS.md
├── graph_research/
│   ├── graph/         # Bounded dependency-graph planner, native ReAct & Qwen-Agent SDK baselines
│   ├── agent/         # V3 multi-agent runner, sliding-window evidence locator & counterfactual LightGBM router
│   ├── reader_v2/     # V2 conditional evidence expansion x isolated verification reader
│   ├── reader_v3/     # Reversible source-check memory layer
│   ├── masking/       # Observation Masking baseline adapter (i-DeepSearch protocol)
│   ├── retrieval/     # Dual-GPU decoupled AgentIR-4B dense, BM25 & hybrid retrieval + BCP scorer
│   ├── anchors/       # Core anchor, evidence normalization & runtime abstractions
│   ├── runtime/       # Multi-seed batch orchestration, reserve/recovery & transport
│   ├── reporting/     # Holm-corrected paired significance tests, Pareto curves & masking reports
│   └── assessment/    # HotpotQA / MuSiQue / LongBench development scoring utilities
├── tests/
│   ├── test_search.py # Offline protocol checks for dependency-graph search & false-quote rejection
│   ├── test_reader.py # Offline protocol checks for reversible evidence span checks & conflict routing
│   └── test_policy.py # Observation masking protocol tests (auto-skips if external kernel absent)
├── pyproject.toml
└── LICENSE
```

---

## Quickstart & Offline Unit Tests

```bash
# 1. Editable install
pip install -e .

# 2. Run offline protocol unit tests (no GPU, corpus, or API required)
python -m unittest discover -s tests -p "test_*.py" -v
```

Expected test result: `test_search.py` (4 tests) and `test_reader.py` (5 tests) pass immediately in `< 0.1s`; `test_policy.py` runs automatically when `IDEEPSEARCH_KERNEL` points to the verified upstream i-DeepSearch masking kernel.

---

## Upstream Attributions

- **Benchmarks & Corpora**: [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus), HotpotQA, MuSiQue, LongBench
- **Models & Retrieval**: Qwen3.5-4B, Qwen3-32B (offline judge), [Tevatron / AgentIR-4B](https://github.com/texttron/tevatron)
- **Baseline Frameworks**: [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent), Observation Masking (`i-DeepSearch`), RASER
