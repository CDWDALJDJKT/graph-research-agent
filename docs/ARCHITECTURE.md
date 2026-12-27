# Architecture Overview — `graph-research-agent`

## 1. Dual-GPU Decoupled Local Serving (`graph_research/retrieval/`, `graph_research/runtime/`)

- **GPU 0**: `Qwen3.5-4B` served via `vLLM` (OpenAI-compatible endpoint) shared across all agent roles (`planner`, `reader`, `blind_verifier`, `arbitrator`) with strict prompt/context isolation and zero cross-role memory leakage.
- **GPU 1**: `AgentIR-4B` dense retriever indexing the fixed `100,195`-document BrowseComp-Plus corpus.
- **Offline Judging**: `Qwen3-32B` (BF16) evaluates sealed final predictions strictly offline so judging never interferes with runtime budgets or latency measurements.

---

## 2. Bounded Dependency-Graph Search & Deep Evidence Location

### 2.1 Dependency-Graph Planner (`graph_research/graph/graph.py`, `graph_research/agent/search.py`)
- Represents multi-hop evidence discovery as a bounded graph of query nodes, retrieved document versions, and verified token spans.
- Tracks unresolved sub-conditions and parent quotes explicitly so subsequent hops target missing bridge entities rather than drifting over raw conversation transcripts.

### 2.2 Sliding-Window Evidence Locator (`graph_research/agent/evidence.py`)
- Under an identical `2,560`-token tool budget per search step, `Search.locate` returns `5 x 128`-token document previews first and dynamically opens up to `2 x 960`-token focused sliding windows anchored around query entities—avoiding the severe recall loss of naive prefix truncation on long web documents.

---

## 3. Isolated Blind Verification & Counterfactual Net-Gain Routing

### 3.1 Answer-Blind Verification (`graph_research/agent/`, `graph_research/reader_v3/`)
- Triggered when citations fail span grounding or candidate evidence conflicts.
- Completely hides the initial draft answer from the verifier, forcing independent re-derivation from raw text spans.
- Supports two decision heads:
  - **Rules + Arbitration (`legacy`)**: Arbitration resolution between draft and blind verification (`46.33%` BCP accuracy).
  - **Learned Acceptance & Net-Gain Routing (`joint` / `raser`)**: Cross-fitted utility-aware routing (`45.00%–45.60%` accuracy, `-41%` to `-43%` tokens).

### 3.2 Counterfactual Training Pipeline (`prepare.py`, `collect.py`, `fit.py`, `router.py`, `policy.py`)
1. **Deduplicated Training Pool (`prepare.py`)**: Deduplicates HotpotQA & MuSiQue questions with Jaccard similarity `>= 0.80` to construct `2,304` clean multi-hop training questions.
2. **Same-Prefix Counterfactual Forking (`collect.py`)**: Captures the exact draft prefix for each training question and forks parallel trajectories for *blind review* vs *extra search* from the identical prefix state.
3. **4-Fold Cross-Fitted Acceptance Gate + Action-Specific LightGBM (`fit.py`, `policy.py`)**: Fits out-of-fold acceptance probabilities and four LightGBM heads predicting `P(fix)`, `P(harm)`, `E[cost]`, and `P(end)` per candidate action, selecting actions maximizing net expected gain under latency/token constraints.
