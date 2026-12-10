# UnimNeuron: Automatic Connective Selection for Interpretable Evolving Neuro-Fuzzy Systems

This repository provides a **reproducible and anonymous research codebase** accompanying the paper:

> *UnimNeuron: Automatic Connective Selection for Interpretable Evolving Neuro-Fuzzy Rules*

The project introduces the **UnimNeuron**, a novel neuro-fuzzy neuron whose logical connective
(AND / OR / COMP) is **automatically selected from data**, enabling transparent and adaptive
rule-based reasoning in **non-stationary data streams**.

---

## 🔹 Quick Start

```bash
git clone https://github.com/pdecampossouza/UnimNeuron-EvolvingNF.git
cd UnimNeuron-EvolvingNF
pip install -r requirements.txt
python exp_sota_comparison.py
python exp_ablation.py
```

All figures, LaTeX tables, and exported rules will be generated automatically.

---

## 📁 Repository Structure

```
UnimNeuron-EvolvingNF/
├── ENF_UnimNeuron_PA.py
├── ENF_UnimNeuron_Safe.py
├── exp_sota_comparison.py
├── exp_ablation.py
├── results_exp/
│   └── <dataset_name>/
│       ├── *_acc_all_models.png
│       ├── *_rules_all_models.png
│       ├── rules_*.tex
│       └── summary tables (.tex)
├── results_exp2/
│   └── <dataset_name>/
│       ├── *_acc_ablation.png
│       └── ablation summary (.tex)
├── README.md
```

---

## 🔬 Experiments

### Experiment 1 – State-of-the-Art Comparison
- Benchmarks UnimNeuron models against evolving fuzzy systems
- Evaluated under **prequential (test-then-train)** protocol
- Includes accuracy, rule growth, drift markers, and statistical tests

Run:
```bash
python exp_sota_comparison.py
```

---

### Experiment 2 – Ablation Study
Evaluates the contribution of each UnimNeuron component:
- FULL, FIXED_AND, FIXED_OR, FIXED_COMP, NO_W

Run:
```bash
python exp_ablation.py
```

---

## 🔍 Interpretability & Rules

Each UnimNeuron corresponds to the **antecedent of a fuzzy rule**.
Rules are automatically exported in LaTeX, including:
- Feature names
- Linguistic labels
- Feature relevance weights
- Logical regime statistics (AND / OR / COMP)

---

## 📦 Dependencies

Main dependencies:
```
numpy
matplotlib
tqdm
river
evolvingfuzzysystems
scipy
scikit-posthocs
```

---

## 📝 Anonymity & Reproducibility

This repository is structured for **anonymous peer review**.
All results reported in the paper can be reproduced by running the scripts.


---

## 🔍 Experimental protocol

All streams follow a **prequential test-then-train** protocol.  
Features are min–max normalized to `[0,1]`.  
Reported metrics include accuracy, rule growth, runtime, and stability indicators.

---

## 🔍 Interpretability

The repository supports exporting **human-readable fuzzy rules** for UnimNeuron-based models, including:
- feature relevance weights,
- adaptive connective behavior (AND / OR / COMP),
- rule support and dispersion,
- class preferences.

These exports are intended to support interpretability analysis in the paper.

---

## 📝 Reproducibility notes

- Synthetic datasets use fixed random seeds.
- Minor numerical differences may occur across platforms.
- Repository is anonymized for double-blind review.

---

## 📖 License and citation

License: to be defined.  
Citation details will be added after publication.

---

## DSM_T26 Contributions: Stream-Noise Robustness & Modular Extensions (`M1–M5`)

Building on the original UnimNeuron codebase above, this project (`DSM_T26`) extends `ENF_Unim_Safe` to study robustness under **feature noise**, **label noise**, and **combined noise** across both **capped** (maximum 5 rules) and **uncapped** rule-base regimes.

### Implemented Modules (`src/dsm_t26/`)

- **M1 — Global Feature-Weight Smoothing** (`--beta`, `exp_weight_smoothing.py`): Exponentially smooths global feature relevance weights across refreshes.
- **M2 — Confidence-Based Weight Shrinkage** (`--confidence-shrinkage`, `confidence_shrinkage.py`): Shrinks feature weights based on class support and split-window stability.
- **M3 — Hysteresis Weight Update Controller** (`--hysteresis-threshold`, `--hysteresis-k`, `hysteresis_module.py`): Requires a minimum weight variation over consecutive refreshes before updating global weights.
- **M4 — Weighted Novelty Distance** (`--module4 on`, `module4_weighted_novelty.py`): Integrates feature relevance weights directly into the Chebyshev novelty distance ($D_{WCheb}$) used for rule allocation.
- **M5 — Local-Weight Refresh** (`--local-refresh-eta`, `local_weight_refresh.py`): Nudges each rule's stored local weights toward the global feature-weight vector at every refresh.

### Additional Codebase Files

```text
├── pyproject.toml                         # Project configuration (Python >= 3.12, uv)
├── src/dsm_t26/
│   ├── exp_feature_noise.py               # Main noise experiment runner (clean / feature / label / both)
│   ├── exp_feature_noise_capped.py        # Capped-rule baseline runner (max 5 rules)
│   ├── exp_feature_noise_uncapped.py      # Uncapped-rule experiment runner
│   ├── exp_label_noise.py                 # Label-noise experiment runner
│   ├── exp_weight_smoothing.py            # Standalone M1 experiment runner
│   ├── confidence_shrinkage.py            # M2 implementation
│   ├── hysteresis_module.py               # M3 implementation
│   ├── module4_weighted_novelty.py        # M4 implementation
│   ├── local_weight_refresh.py            # M5 implementation
│   ├── modules_config.py                  # Module combination naming & CLI tags
│   ├── metrics.py                         # Structural, stability, and runtime metrics
│   ├── plot_combinations.py               # 4-noise-mode full & zoomed accuracy plots
│   ├── plot_combo_comparison.py           # Cross-combination combined-noise comparison plots
│   └── plot_uncapped_rule_counts.py       # Rule-count trajectories and created totals plots
├── Commands.txt                           # Exploratory single-seed (seed 42) standalone module runs
├── Results and graphs commands.txt        # Capped experiments, comparisons, and all-model baselines
└── Results and graphs commands uncapped.txt  # Uncapped experiments, baselines, and rule-count plots
```

### Environment Setup

Requires **Python >= 3.12**. Using [`uv`](https://docs.astral.sh/uv/) (recommended):
```bash
uv sync
```

### Reproducing Our Experiments & Plots

Rather than duplicating all CLI commands here, the full command sequences are organized into three files (run from the repository root):

1. **Capped Experiments, Comparison Plots & All-Model Baselines** — see **[Results and graphs commands.txt](Results%20and%20graphs%20commands.txt)**:
   - Runs all 6 module configurations (`M1+M4`, `M2+M4`, `M3+M4`, `M4`, `M5`, `M1+M2+M3+M4`) across the 4 noise modes (`clean`, `feature` $\sigma=0.2$, `label` $20\%$, `both`) on `Bananas_real` and `ConceptDrift_Agrawal`.
   - Runs the 5-rule capped baseline without modules (`exp_feature_noise_capped.py`) and all-model baselines under `results_all_models/`.
   - Generates per-combo 4-noise plots (`plot_combinations.py`), cross-combination comparison plots (`plot_combo_comparison.py`), and `plots_all_models_per_mode/`.

2. **Uncapped-Rule Experiments & Rule-Count Plots** — see **[Results and graphs commands uncapped.txt](Results%20and%20graphs%20commands%20uncapped.txt)**:
   - Runs the same 6 module configurations and baseline with the 5-rule cap disabled (`exp_feature_noise_uncapped.py`, rule merging kept enabled).
   - Generates uncapped accuracy curves (`plot_combinations.py`) and rule-count / created-total plots (`plot_uncapped_rule_counts.py`).

3. **Exploratory Standalone Module Runs (Single Seed)** — see **[Commands.txt](Commands.txt)**:
   - Quick single-seed (`--seeds 42`) runs of isolated modules (baseline, M2, M3, M4, M5, and `M2+M3+M4`).

### Logged Metrics & Evaluation Details

- **Protocol:** Single-pass prequential (*test-then-train*) on `Bananas_real` (5,000 samples, 2 features) and `ConceptDrift_Agrawal` (10,000 samples, 9 features), with features min–max normalized to $[0, 1]$.
- **Outputs:** Each run saves `raw_results.csv` and per-step `.npz` curves recording accuracy, Macro-F1, rule counts (`rules_final`, `rules_created`, `rules_removed`, `churn_per_1000`, `inflation_ratio`), feature-weight stability (`w_l1_mean`, `w_rule_corr`), and runtime (`ms_per_sample`).
