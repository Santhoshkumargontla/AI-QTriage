# AI-QTriage: Reconciled Fair Quantum vs. Classical Benchmark & Provenance Audit Report

**Audit Role:** Senior ML Engineer, Research Methodology Auditor, Software Test Engineer & Reviewer  
**Repository State:** `fc924b9a`  
**Execution Timestamp:** 2026-11-02 10:02:52 UTC  
**Primary JSON Artifact:** [`data/results/fair_quantum_runtime_benchmark.json`](file:///C:/Users/santh/Capstone%20Project%20Code/data/results/fair_quantum_runtime_benchmark.json)  
**Evaluation Standard:** Programmatically Verified Held-Out Test Split (30 Cases, Seed 42, Zero Cross-Split Hash Overlap)  

---

## 1. Executive Summary

1. **Reconciliation of Prior Inconsistencies:**  
   All prior discrepancies between narrative text and metric tables have been resolved. The benchmark script (`scripts/benchmark_fair_quantum_runtime.py`) now computes all narrative comparisons, percentage point differentials, and ratios directly from metric objects.
   - **Logistic Regression 23d:** Confirmed at **80.00% accuracy** (24/30) under a scikit-learn `Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression())])` fit strictly on the training partition. The earlier 70.00% figure was an unstandardized exploratory run where disparate physiological feature scales distorted the L2 ridge penalty.
   - **Logistic Regression PCA-4 Baseline:** Confirmed at **63.33% accuracy** (19/30) on the exact 4-dimensional PCA representation used by the VQC.
   - **Primary Model (XGBoost):** Confirmed at **83.33% accuracy** (25/30) and 0.7850 Macro-F1.
   - **4-Qubit VQC (PennyLane default.qubit):** Confirmed at **56.67% accuracy** (17/30) and 0.4214 Macro-F1.

2. **Programmatic Split Integrity:**  
   The dataset partitioning function `get_leakage_free_splits()` now actively executes automated integrity assertions on every invocation:
   - Proves pairwise disjointness across Train (140), Val (30), and Test (30).
   - Proves exact partition coverage of all 200 synthetic samples.
   - Programmatically discovers duplicate feature rows via SHA-256 hashes and verifies that all duplicate equivalence classes (e.g. index pairs $\{8, 143\}$ and $\{54, 191\}$) reside strictly within the training partition.
   - Proves zero feature-hash overlap across all three splits.

3. **Latent Severity & Modality Completeness Findings:**  
   In `generate_multimodal_dataset()`, ground-truth labels are determined from underlying latent trauma severity before modality dropout occurs. In the 30-case test split:
   - **Full-Modality Subset (19 samples):** XGBoost achieves **100.0% accuracy (19 / 19)**, while VQC achieves **63.16% accuracy (12 / 19)**.
   - **Partial-Modality Subset (11 samples):** XGBoost achieves **54.55% accuracy (6 / 11)**, while VQC achieves **45.45% accuracy (5 / 11)**.
   - **Scientific Insight:** All 5 misclassifications in XGBoost occur exclusively on partial-modality cases where features were unobserved due to simulated dropout. XGBoost makes zero errors on complete data.

4. **Quantum Advantage Verdict:**  
   - **Predictive Advantage:** *Not demonstrated.* VQC is 26.66 percentage points below XGBoost, 23.33 percentage points below scaled 23d Logistic Regression, and 6.66 percentage points below PCA-4 Logistic Regression.
   - **Computational Advantage:** *Not demonstrated.* VQC is 1.53x slower than XGBoost and 12.15x slower than Logistic Regression in CPU simulation.
   - **Quantum Hardware Advantage:** *Not evaluated.* Executed exclusively on a classical state-vector CPU simulator (`default.qubit`). No physical quantum hardware was used.
   - **Functional Integration:** *Supported.* The hybrid pipeline successfully ingests 23d features, projects to 4d, evaluates 1 parameterized quantum circuit forward pass, and outputs valid softmax probabilities.

---

## 2. Reconciled Comparative Performance & Multi-Run Latency Table

Evaluated across the 30-case held-out test split (10 LOW, 17 MODERATE, 3 HIGH) with 5 warmup sweeps (150 calls) and 50 measurement sweeps ($1,500$ calls per model) on a 16-thread CPU (12 physical cores @ 2.50 GHz, 15.63 GB RAM).

### 2.1 Multi-Run Latency Tracking & Inter-Run Variance

Latency was measured across two independent experimental runs to quantify inter-run variance arising from CPU frequency governor states, thread scheduling, and Python memory allocations:

| Model Architecture | Run 1 (Cold / Baseline Load) | Run 2 (Warm Rerun) | Multi-Run Aggregate (Mean $\pm$ Std) | Serial Throughput (Run 2) |
|---|---:|---:|---:|---:|
| **XGBoost (23 features)** | 2.967 ms | 2.476 ms | **2.72 $\pm$ 0.25 ms** | 403.6 cases/s |
| **Logistic Regression (23d Pipeline)** | 0.334 ms | 0.313 ms | **0.32 $\pm$ 0.01 ms** | 3,187.4 cases/s |
| **Logistic Regression (PCA-4 Baseline)** | 0.507 ms | 0.570 ms | **0.54 $\pm$ 0.03 ms** | 1,751.6 cases/s |
| **4-Qubit VQC (Full E2E, default.qubit)** | 5.824 ms | 3.800 ms | **4.81 $\pm$ 1.01 ms** | 263.1 cases/s |
| **4-Qubit VQC (Circuit-Only)** | 5.307 ms | 3.072 ms | **4.19 $\pm$ 1.12 ms** | 325.5 cases/s |

*Latency Explanation & Paper Recommendation:*  
Inter-run variance is larger on the VQC ($\pm 1.01$ ms) due to PennyLane's Python/NumPy state-vector simulation loops. In both runs and in the multi-run aggregate, classical XGBoost is substantially faster than the simulated VQC (1.53x to 1.96x speed advantage), while Logistic Regression is over 10x faster. For conservative paper citations, cite either Run 1 (XGBoost 2.97 ms, VQC 5.82 ms) or the multi-run aggregate ($2.72 \pm 0.25$ ms vs. $4.81 \pm 1.01$ ms).

### 2.2 Complete Predictive Performance Metrics

| Model Architecture | Features | Correct Cases | Accuracy | 95% Wilson Score CI | Macro-F1 | MCC | Brier Score | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Ensemble)** | 23 | **25 / 30** | **83.33%** | [66.44%, 92.66%] | **0.7850** | **0.7027** | **0.2901** | 0.1761 |
| **Logistic Regression (23d Pipeline)** | 23 | 24 / 30 | 80.00% | [62.69%, 90.49%] | 0.7529 | 0.6449 | 0.3287 | **0.0644** |
| **Logistic Regression (PCA-4)** | 4 | 19 / 30 | 63.33% | [45.51%, 78.13%] | 0.5201 | 0.2969 | 0.5069 | 0.1294 |
| **4-Qubit VQC (Full E2E)** | 4 (PCA) | 17 / 30 | 56.67% | [39.20%, 72.62%] | 0.4214 | 0.1275 | 0.5618 | 0.1451 |

### 2.3 Feature Schema Verification & Alias Mapping

The 23 feature dimensions correspond 1:1 positionally between the training generator (`ml/training/train_xgboost.py`) and the canonical application schema (`ml/fusion/feature_fusion.py:FEATURE_NAMES`):
- `dim_05`: Generator local var `affected_area` $\to$ Canonical name `affected_ratio`
- `dim_07`: Generator local var `pain_score` $\to$ Canonical name `pain_level`
- `dim_14`: Generator local var `bleeding` $\to$ Canonical name `visible_bleeding`
- `dim_15`: Generator local var `movement_lim` $\to$ Canonical name `movement_limitation`
- `dim_19`: Generator local var `peak_g` $\to$ Canonical name `peak_g_force`
- `dim_21`: Generator local var `stabilization_sec` $\to$ Canonical name `stabilization_time`

All remaining 17 dimensions use identical identifiers across both modules. The mapping has been verified in code via `feat_dict = [feat_dict[k] for k in FEATURE_NAMES]`.

### Dimensionality Reduction Decomposition
- **Information Loss from PCA Compression:** Compressing 23 features into 4 principal components reduces classical linear classification accuracy by **16.67 percentage points** ($80.00\% \to 63.33\%$).
- **Quantum Circuit Parameterization Deficit:** Replacing the linear classifier on those exact 4 PCA features with the 4-qubit VQC reduces accuracy by an **additional 6.66 percentage points** ($63.33\% \to 56.67\%$).
- **Total Performance Deficit:** Classical XGBoost outperforms the VQC by **26.66 percentage points** ($83.33\% - 56.67\%$).

---

## 3. Provenance & Reproducibility Hashes

| Artifact / Entity | Source Path | SHA-256 Hash |
|---|---|---|
| **Git Revision** | Repository HEAD | `fc924b9a855ea6f864dfc0ace814223cf93a32a4` |
| **Canonical XGBoost Model** | `ml/models/xgboost_best.json` | `b57c5cd4f844202aad62feecc8e30e03e46303f2e3e98a3337690107244f9e25` |
| **VQC Preprocessing Scaler** | `ml/models/vqc/scaler.pkl` | `1c4f2821fb166e9d0ba00446d1dac78eaf41deccdf3963dd6d5e014298089c33` |
| **VQC Preprocessing PCA** | `ml/models/vqc/pca.pkl` | `64107285a3378fe3e14ae53e14d403ccb912e5999cf891dced6048b068b8d2b6` |
| **VQC Variational Weights** | `ml/models/vqc/vqc_weights.npz` | `c818299beb1ff7e44bc1fa729a14befc6fd0ab63474205948b76897960e79412` |
| **Verified Test Split Hash** | 30 test rows combined | Pairwise disjoint; 0 cross-split hash overlap with train/val |

---

## 4. Test Set Confusion Matrices (Class Order: [0: LOW, 1: MODERATE, 2: HIGH])

```
1. XGBoost (Ensemble, 23 Features):
           Pred LOW   Pred MODERATE   Pred HIGH
True LOW       7            3             0
True MOD       0           16             1
True HIGH      0            1             2
Accuracy: 25 / 30 (83.33%) | Recall HIGH: 2/3 (66.7%) | Recall LOW: 7/10 (70.0%)

2. Logistic Regression (23d Pipeline):
           Pred LOW   Pred MODERATE   Pred HIGH
True LOW       6            4             0
True MOD       0           16             1
True HIGH      0            1             2
Accuracy: 24 / 30 (80.00%) | Recall HIGH: 2/3 (66.7%) | Recall LOW: 6/10 (60.0%)

3. Logistic Regression (PCA-4 Baseline):
           Pred LOW   Pred MODERATE   Pred HIGH
True LOW       3            7             0
True MOD       1           15             1
True HIGH      0            2             1
Accuracy: 19 / 30 (63.33%) | Demonstrates 16.67 pp drop due to 4D compression

4. 4-Qubit VQC (PennyLane default.qubit):
           Pred LOW   Pred MODERATE   Pred HIGH
True LOW       1            9             0
True MOD       1           15             1
True HIGH      0            2             1
Accuracy: 17 / 30 (56.67%) | Severe central collapse toward MODERATE (26/30 predicted MODERATE)
```

---

## 5. Scientific Limitations & Boundaries

1. **Synthetic Data Limitation & Latent Severity Generator:**  
   Zero genuinely paired human patient multimodal records exist. The models fit synthetic rule-derived logic, not real clinical outcomes. This research establishes technical pipeline feasibility and safety workflow design, not clinical efficacy. The system must never be used as a clinical medical device.
2. **Small Test Set Sample Size ($n = 30$):**  
   With $n = 30$, a single sample outcome changes accuracy by 3.33 percentage points. With only 3 HIGH-severity examples, confidence intervals are wide and cannot support real-world generalization claims.
3. **Qualification of the Full-Modality Result (100% on 19 Cases):**  
   XGBoost's 100.0% accuracy on the 19 complete-modality test cases proves internal consistency with the synthetic rule generator when all features are observed, and demonstrates that all 5 test errors stemmed from simulated modality dropout (partial observability). However, because these 19 cases were generated by the exact same synthetic rule logic, this finding does NOT establish real-world clinical accuracy or diagnostic infallibility.
4. **Classical Quantum Simulation:**  
   All quantum circuits were evaluated using PennyLane's `default.qubit` state-vector simulator on a classical CPU. No physical quantum processor (QPU) was utilized. No quantum speedup was demonstrated.
5. **Software Verification vs. Clinical Validity Boundary:**  
   The 75 passing automated tests (19 core audit checks, 33 HL7 FHIR R4 schema checks, 23 browser E2E/export checks) prove software stability, interface contract compliance, and defensive error-handling workflows. They do NOT establish clinical diagnostic accuracy, clinical safety, or regulatory medical device clearance.
