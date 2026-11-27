# Residual Context in Neural Spectral Capacity for Architecture Design

**CS5491 Artificial Intelligence — Final Project Repository (Group G032)**

This self-contained CPU-only repository implements and evaluates a graph-aware residual-context heuristic modification to **Neural Spectral Capacity (NSC)** ([Zhu, Zhao, and Lu, 2026](https://arxiv.org/abs/2609.23087)) on the CS5491 200-architecture GPT-2/Transformer-XL benchmark panel attributed to **LiteTransformerSearch** ([Javaheripi et al., NeurIPS 2022](https://arxiv.org/abs/2203.02094)).

---

## 1. Task and Method Summary

Original NSC estimates layer capacity from weight-matrix dimensions at Gaussian initialization ($\sigma = 0.02$) via the Marchenko-Pastur (MP) law and sums matrix capacities across all layers:

$$A_\ell = 3 H_\ell \psi_{\mathrm{MP}}(d, d / H_\ell, 0.02) + \psi_{\mathrm{MP}}(d, d, 0.02), \qquad F_\ell = 2 \psi_{\mathrm{MP}}(d, f_\ell, 0.02), \qquad S_0 = \sum_{\ell=1}^{L} (A_\ell + F_\ell).$$

Because $S_0$ is purely additive, permuting feed-forward network (FFN) widths across layers leaves the score unchanged. To test whether accounting for preceding residual capacity improves ranking or fixed-budget selection, we retain full attention weight $A_\ell$ and discount layer $\ell$'s FFN term by relative preceding capacity $r_\ell$:

$$r_\ell = \frac{\sum_{j=1}^{\ell-1} (A_j + F_j)}{S_0}, \qquad S_\alpha = \sum_{\ell=1}^{L} \left( A_\ell + \frac{F_\ell}{1 + \alpha r_\ell} \right).$$

- **Mechanism Ablation (`ablation`):** $\alpha = 0$, recovering $S_0$ identically.
- **Matched Position-Only Control (`position_control`):** replaces $r_\ell$ with normalized one-based layer index $(\ell - 1) / L$ at the same $\alpha$ to isolate capacity allocation from layer depth.
- **Starter Teaching Example (`position_example`):** weights whole layers by $\ell / L$.
- **Development Selection & Freeze Protocol:** Maximizing Spearman $\rho$ against negative validation perplexity over $\alpha \in \{0, 0.25, 0.5, 1, 2\}$ on the 100 development architectures selected $\alpha = 2.0$ (for both the primary matched-$\alpha$ rule and independent tuning of `position_control`). All scoring code, parameters, baselines, and evaluation rules were frozen in Git prior to reading or evaluating `data/final_labels.json` (see [`FROZEN_PROTOCOL.md`](FROZEN_PROTOCOL.md)).

---

## 2. Environment Setup

- **Core verification, scoring, and evaluation:** **Python 3.9+** standard library only (`requirements.txt` contains no third-party dependencies). No GPU, model training, network access, or API keys are used.
- **Optional figure generation (`generate_figures.py`):** `matplotlib >= 3.5` (`pip install -r requirements-plot.txt`). Pre-rendered 300-DPI PNG and vector PDF figures are also tracked in `figures/`.

```sh
git clone https://github.com/WR2727/cs5491-neural-spectral-capacity.git
cd cs5491-neural-spectral-capacity
python --version  # Python 3.9 or later
```

*(Note: `.gitattributes` enforces LF line endings on `/data/*.json` so SHA-256 data-integrity checks succeed identically on Windows, macOS, and Linux.)*

---

## 3. Data Provenance and Integrity

All six small JSON files from the official CS5491 `nsc-starter` (`CS5491-202627A-v1`) package are bundled in `data/` and verified by `check_starter.py` against the SHA-256 digests published in `data/provenance.json`:

| File | Description | Official SHA-256 |
|---|---|---|
| `data/architectures.json` | 200 GPT-2/Transformer-XL configs (`adaptive=true`, `mem_len=192`, `pre_lnorm=false`, $d \in \{64,128,256,512\}$, $L \in [2,16]$) | `4e1972de8e7bb75c1c796ba44899c1fc174f840e46e3bebc6120951e8fcc3638` |
| `data/resources.json` | Archived parameter breakdowns (`total` used directly for budgets; component fields overlap) | `ef3c889a22a876a184fcdc6d51445a3f03d719eed0f8a4ed4493a0da3523ebdc` |
| `data/splits.json` | Disjoint width-stratified hash split: 100 `development` IDs and 100 `final` IDs | `28cdee2b18380d1f843d5a8e7126b4e3584a506435f90f8fd241408ed193f6a6` |
| `data/development_labels.json` | Validation perplexity (`valid_ppl`) for the 100 development architectures | `3451d481876a07c7ede1df6de606b6239f4cad097dd63b1de4d3895e568ed482` |
| `data/final_labels.json` | Held-out test perplexity (`test_ppl`) for the 100 final architectures (added after protocol freeze) | `9e849ec8ba53f5ca8d40f54cc05d79beec332250d0c3c419e2c6470b39853565` |
| `data/provenance.json` | Upstream attribution, split construction notes, limitations, and file hashes | *(metadata manifest)* |

---

## 4. Exact Reproduction Commands, Expected Outputs, and Runtimes

Reference timings below were recorded on an Intel Core Ultra 9 275HX CPU (Windows 11, Python 3.13.5). Run without Python's `-O` flag so all `assert` checks remain active.

### 4.1 Verify Starter Identities, Splits, and All Data SHA-256 Hashes (~0.2 s)

```sh
python -B check_starter.py
```

**Expected output:**
```text
PASS: MP identities/convergence, reorder controls, resource arithmetic,
rank ties, selection, 200 configurations, split separation and all data hashes.
Toy original NSC: 121.820169804 (both orders)
Toy position example: 96.957958136 vs 85.772296570
```

### 4.2 Reproduce Development-Split Milestone Sweep and Checks (~1.9 s)

```sh
python -B run_milestone.py --output development_results.json
```

**Expected output:**
```text
PASS: MP identities/convergence, reorder controls, resource arithmetic,
rank ties, selection, 200 configurations, split separation and development data hashes.
Toy original NSC: 121.820169804 (both orders)
Toy position example: 96.957958136 vs 85.772296570
PASS: mechanism checks and exact baseline recovery on 100 development designs.
PASS: alpha-zero evaluation matches the supplied development reference.
Capacity alpha: 2; independent position alpha: 2.
Results: .../development_results.json
```

### 4.3 Run Frozen Standalone Evaluation on Held-Out Final Split (~0.2 s)

```sh
python -B evaluate.py --split final --output final_results.json
```

**Expected output:**
```text
original_nsc         rho=  0.965941 tau=  0.843232 controlled_tau=  0.329730
position_example     rho=  0.968977 tau=  0.853333 controlled_tau=  0.318919
student              rho=  0.970285 tau=  0.853737 controlled_tau=  0.318919
ablation             rho=  0.965941 tau=  0.843232 controlled_tau=  0.329730
position_control     rho=  0.969457 tau=  0.853737 controlled_tau=  0.318919
reported_parameters  rho=  0.741854 tau=  0.589495 controlled_tau=  0.275676
reference_flops      rho=  0.965101 tau=  0.842424 controlled_tau=  0.329730
100 final architectures; 8 budget/k combinations
Full results: final_results.json
```

### 4.4 Reproduce Complete Final Report Tables, Diagnostics, and Case Studies (~2.5 s)

```sh
python -B run_final.py --output final_study_results.json --final-output final_results.json
```

**Expected output:** Prints `PASS` for all starter and 200-architecture mechanism checks, followed by complete ranking (`rho`, `tau_b`, `ctrl_tau_b`, concordant counts, ties) and budgeted-selection (`10M`, `20M`, `30M`, `50M` at `k = 1, 3`) summaries for both `DEVELOPMENT` and `FINAL` splits, and writes `final_study_results.json` (including synthetic interventions at $\alpha \in \{1, 2\}$, $r_\ell$ vs. $(\ell-1)/L$ collinearity, cross-width vs. same-width pair decompositions, size-controlled pair disagreements, top-3 candidate profiles, and cold/warm scoring times: ~0.14 s cold and < 1 ms warm per 100 architectures).

### 4.5 Regenerate Final Report Figures (~1.5 s, requires `matplotlib`)

```sh
python -B generate_figures.py --outdir figures
```

**Expected output:** Writes `figures/fig1_mechanism_and_ranking.{png,pdf}` and `figures/fig2_selection_and_embeddings.{png,pdf}`.

---

## 5. Repository Structure and Module Guide

- `nsc.py` — Starter MP quadrature (`psi_mp`), schema validation (`layers`), separated per-layer `(attention, ffn)` capacities (`capacity_components`), additive baseline (`original_nsc`), starter positional baseline (`position_example`), and simplified projection/FLOP calculator (`resource_estimate`).
- `student_score.py` — Frozen FFN residual-context discount (`score` at `ALPHA = 2.0`), exclusive prefix fraction calculator (`preceding_fractions`), matched position-only control (`position_control`), and zero-alpha ablation (`ablation`).
- `evaluate.py` — Ranking correlations (Spearman $\rho$ and Kendall $\tau_b$ against negative PPL with 12-significant-digit score canonicalization), size-controlled pair statistics (`same d_model` and `min(total)/max(total) >= 0.90`), and 200-trial seeded top-$k$ budgeted selection (`seed = 202627 + cap + k`).
- `check_starter.py` — Standalone verification of MP identities, quadrature convergence, toy reorder invariants, resource arithmetic, 100/100 split disjointness, and SHA-256 file hashes.
- `run_milestone.py` — Development-only mechanism verification, $\alpha$-grid sweep, starter reference check (`expected_development.json`), and cold/warm timing benchmark (`development_results.json`).
- `run_final.py` — Complete development + held-out final reproduction pipeline producing `final_results.json` and `final_study_results.json` with all report diagnostics and case-study profiles.
- `generate_figures.py` — Reproduces the two multi-panel figures (`figures/fig1_mechanism_and_ranking.png`, `figures/fig2_selection_and_embeddings.png`) used in the final report.
- `FROZEN_PROTOCOL.md` — Pre-final freeze specification locked in commit `4c16d9d18daf0e7a0161540c9b4de88fa6bd9015` (`tag: protocol-freeze`) before reading `data/final_labels.json`.
- `STARTER_README.md` — Original unmodified CS5491 starter documentation.

---

## 6. Version History

- Tag `milestone` (`41abac5cf174434b8aafcdf80d8fde3c2c061911`): Submitted development-only milestone package.
- Tag `protocol-freeze` (`4c16d9d18daf0e7a0161540c9b4de88fa6bd9015`): Pre-evaluation protocol lock recorded prior to accessing `data/final_labels.json` (`nsc.py`, `student_score.py`, `evaluate.py`, `check_starter.py`, and `run_milestone.py` remain byte-for-byte unchanged thereafter).
- Tag `final`: Complete reproducible final project release evaluated on both splits.
