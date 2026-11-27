# Frozen Final-Evaluation Protocol (CS5491 Group G032)

This document locks all scoring formulas, hyperparameters, baselines, evaluation metrics, size-control filters, and budgeted-selection rules **before** accessing or evaluating `data/final_labels.json`.

## 1. Base Milestone Version and Locked Core Modules

- **Milestone base commit:** `41abac5cf174434b8aafcdf80d8fde3c2c061911` (tag: `milestone`)
- **Locked Git blob hashes (unchanged from milestone):**
  - `nsc.py`: `cedf178cce89dc5180efc58747979201d85ce88a`
  - `student_score.py`: `54b88665300e2f0f53899eea2e467e162248822d`
  - `evaluate.py`: `8e781811d820c1929771b5813b5319046c61ed73`
  - `check_starter.py`: `b6bd1acf7970edc9a2afeb73e6f09f55e9b95394`
  - `run_milestone.py`: `d879e9d7e81893a69477da844cde91a1d4f1c3e7`

## 2. Frozen Scoring Formulas and Hyperparameter

For an architecture with hidden width $d$, depth $L$, per-layer head counts $H_\ell$, per-layer FFN inner widths $f_\ell$ ($\ell = 1, \dots, L$), and fixed initialization standard deviation $s = 0.02$:

- **Per-layer baseline components (512-step Marchenko-Pastur Simpson quadrature $\psi_{\mathrm{MP}}$):**
  - Attention capacity: $A_\ell = 3 H_\ell \psi_{\mathrm{MP}}(d, d / H_\ell, s) + \psi_{\mathrm{MP}}(d, d, s)$
  - FFN capacity: $F_\ell = 2 \psi_{\mathrm{MP}}(d, f_\ell, s)$
- **Original NSC (`original_nsc`) and Mechanism Ablation (`ablation`, $\alpha = 0$):**
  $$S_0 = \sum_{\ell=1}^{L} (A_\ell + F_\ell)$$
  Embeddings, biases, normalization layers, and the vocabulary head are excluded consistently across $S_0$, $r_\ell$, and all discounted scores.
- **Proposed Residual-Context Capacity Discount (`student`, `student_score.score`):**
  $$r_\ell = \frac{\sum_{j=1}^{\ell-1} (A_j + F_j)}{S_0}, \qquad S_\alpha = \sum_{\ell=1}^{L} \left( A_\ell + \frac{F_\ell}{1 + \alpha r_\ell} \right)$$
- **Matched Position-Only Control (`position_control`, `student_score.position_control`):**
  Replaces $r_\ell$ with normalized one-based layer index $(\ell - 1)/L$ under the same discount functional form:
  $$S_{\alpha}^{\mathrm{pos}} = \sum_{\ell=1}^{L} \left( A_\ell + \frac{F_\ell}{1 + \alpha (\ell - 1)/L} \right)$$
- **Locked Hyperparameter Selection:**
  - Development tuning grid: $\alpha \in \{0.0, 0.25, 0.5, 1.0, 2.0\}$.
  - Selection rule: maximize Spearman $\rho$ against negative validation perplexity (`-valid_ppl`) on the 100 development architectures, breaking exact ties toward smaller $\alpha$.
  - **Frozen value:** $\alpha = 2.0$ (`ALPHA = 2.0` in `student_score.py`). Both the primary matched-$\alpha$ policy and independent tuning of `position_control` on the development grid select $\alpha = 2.0$.

## 3. Frozen Baselines, Metrics, and Selection Rules

- **Evaluated Split:** `final` (`splits.json["final"]`, 100 held-out architectures disjoint from `development`).
- **Outcome Target:** archived test perplexity (`test_ppl` in `data/final_labels.json`, expected SHA-256 `9e849ec8ba53f5ca8d40f54cc05d79beec332250d0c3c419e2c6470b39853565` per `data/provenance.json`). Quality is `-test_ppl` so larger heuristic scores predict better performance (lower perplexity).
- **Score Canonicalization:** `float(format(value, '.12g'))` (12 significant digits) prior to rank and pair comparisons.
- **Compared Methods:**
  1. `original_nsc`: baseline additive NSC $S_0$
  2. `ablation`: $S_\alpha$ at $\alpha = 0$ (verifies exact recovery of $S_0$)
  3. `position_example`: starter teaching baseline $\sum_{\ell=1}^L (\ell / L)(A_\ell + F_\ell)$
  4. `student`: residual-context capacity discount $S_\alpha$ at frozen $\alpha = 2.0$
  5. `position_control`: position-only FFN discount $S_\alpha^{\mathrm{pos}}$ at frozen $\alpha = 2.0$
  6. `reported_parameters`: archived `resources[id]["total"]`
  7. `reference_flops`: `2 * (P_proj + 2 * L * 384 * d)` dense reference FLOPs per query token
  8. `random` (selection only): uniform sampling without replacement from the feasible pool
- **Ranking Metrics:**
  - Full-panel Spearman $\rho$ (average one-based ranks for ties) across all 100 architectures.
  - Full-panel Kendall $\tau_b$ across all $\binom{100}{2} = 4,950$ pairs, reporting concordant, discordant, score-only ties, quality-only ties, and both-ties counts.
  - Restricted size-controlled $\tau_b$ across pairs with identical `d_model` and `min(total) / max(total) >= 0.90`, reporting exact pair and tie counts.
- **Budgeted Selection Protocol:**
  - Parameter caps: `10,000,000`, `20,000,000`, `30,000,000`, and `50,000,000` on archived `total` parameters.
  - Candidate budgets: $k \in \{1, 3\}$ evaluated on identical feasible pools (`total <= cap`).
  - Repeat trials: `200` trials per `(cap, k)` using deterministic PRNG seed `202627 + cap + k`, randomizing only exact 12-digit score ties for heuristic methods and sampling $k$ distinct candidates uniformly for `random`.
  - Reported quantities: feasible pool count, pool oracle PPL, mean best revealed PPL, mean regret (`mean_best_ppl - oracle_ppl`), and population SD across the 200 selection/tie-breaking trials (`sd_best_ppl`).

## 4. Holdout Attestation and Post-Freeze Policy

At the time of this commit, `data/final_labels.json` is absent from the repository and has not been inspected or evaluated during the independent development audit. Following this commit, `data/final_labels.json` from the official `nsc-starter` archive will be verified against its published SHA-256 hash and evaluated once under the frozen commands:

```sh
python -B check_starter.py
python -B evaluate.py --split final --output final_results.json
```

No scoring function, hyperparameter, baseline, filter, or tie-breaking rule will be modified after viewing final test outcomes.
