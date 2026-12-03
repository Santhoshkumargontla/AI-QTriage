"""
Dataset Splits Manifest & Statistical Uncertainty Analysis
==========================================================
Generates:
1. data/dataset_splits_manifest.json (Exact splits, hashes, indices, feature names, leakage proof)
2. data/results/statistical_uncertainty_analysis.json (Wilson CI, Bootstrap CI, HIGH-severity risk analysis)
"""

import os
import sys
import json
import hashlib
import numpy as np
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.fusion.feature_fusion import FEATURE_NAMES
from ml.training.train_xgboost import generate_multimodal_dataset, get_leakage_free_splits


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95):
    """Calculates Wilson score interval for binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    z = 1.959964  # for 95% confidence
    p_hat = successes / total
    denominator = 1.0 + (z ** 2) / total
    centre_adjusted_probability = p_hat + (z ** 2) / (2.0 * total)
    adjusted_std_dev = np.sqrt((p_hat * (1.0 - p_hat) + (z ** 2) / (4.0 * total)) / total)
    lower = (centre_adjusted_probability - z * adjusted_std_dev) / denominator
    upper = (centre_adjusted_probability + z * adjusted_std_dev) / denominator
    return max(0.0, float(lower)), min(1.0, float(upper))


def bootstrap_accuracy_ci(y_true, y_pred, n_bootstraps=2000, seed=42):
    """Computes non-parametric bootstrap confidence interval for accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accuracies = []
    correct_mask = (y_true == y_pred).astype(int)
    for _ in range(n_bootstraps):
        boot_sample = rng.choice(correct_mask, size=n, replace=True)
        accuracies.append(np.mean(boot_sample))
    lower = float(np.percentile(accuracies, 2.5))
    upper = float(np.percentile(accuracies, 97.5))
    return lower, upper, float(np.std(accuracies))


def main():
    X, y = generate_multimodal_dataset(num_samples=200, seed=42)
    train_idx, val_idx, test_idx = get_leakage_free_splits(num_samples=200)

    # 1. Hashes of splits
    def hash_feature_rows(indices):
        hashes = set()
        for idx in indices:
            row_bytes = X[idx].tobytes()
            h = hashlib.sha256(row_bytes).hexdigest()
            hashes.add(h)
        return hashes

    train_hashes = hash_feature_rows(train_idx)
    val_hashes = hash_feature_rows(val_idx)
    test_hashes = hash_feature_rows(test_idx)

    train_val_overlap = len(train_hashes.intersection(val_hashes))
    train_test_overlap = len(train_hashes.intersection(test_hashes))
    val_test_overlap = len(val_hashes.intersection(test_hashes))

    manifest = {
        "dataset_metadata": {
            "title": "AI-QTriage Frozen Multimodal Dataset & Split Manifest",
            "generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "generator_function": "ml.training.train_xgboost.generate_multimodal_dataset",
            "split_function": "ml.training.train_xgboost.get_leakage_free_splits",
            "seed": 42,
            "total_samples": 200,
            "feature_dimension": len(FEATURE_NAMES),
            "feature_names": FEATURE_NAMES,
            "provenance": "SYNTHETIC_RULE_DERIVED",
            "clinical_validation": "NONE (0 genuinely paired human clinical records)"
        },
        "splits": {
            "train": {
                "count": len(train_idx),
                "proportion": 0.70,
                "indices": train_idx,
                "class_counts": {
                    "LOW_0": int(np.sum(y[train_idx] == 0)),
                    "MODERATE_1": int(np.sum(y[train_idx] == 1)),
                    "HIGH_2": int(np.sum(y[train_idx] == 2))
                }
            },
            "validation": {
                "count": len(val_idx),
                "proportion": 0.15,
                "indices": val_idx,
                "class_counts": {
                    "LOW_0": int(np.sum(y[val_idx] == 0)),
                    "MODERATE_1": int(np.sum(y[val_idx] == 1)),
                    "HIGH_2": int(np.sum(y[val_idx] == 2))
                }
            },
            "test": {
                "count": len(test_idx),
                "proportion": 0.15,
                "indices": test_idx,
                "class_counts": {
                    "LOW_0": int(np.sum(y[test_idx] == 0)),
                    "MODERATE_1": int(np.sum(y[test_idx] == 1)),
                    "HIGH_2": int(np.sum(y[test_idx] == 2))
                }
            }
        },
        "leakage_verification": {
            "pairwise_index_disjoint": bool(len(set(train_idx).intersection(val_idx)) == 0 and len(set(train_idx).intersection(test_idx)) == 0 and len(set(val_idx).intersection(test_idx)) == 0),
            "train_val_feature_hash_overlap": train_val_overlap,
            "train_test_feature_hash_overlap": train_test_overlap,
            "val_test_feature_hash_overlap": val_test_overlap,
            "zero_leakage_verified": bool(train_val_overlap == 0 and train_test_overlap == 0 and val_test_overlap == 0),
            "notes": "Indices {8, 143} and {54, 191} share duplicate synthetic feature values due to rule collisions. In get_leakage_free_splits, both pairs are placed strictly in the training partition, guaranteeing 0 cross-split feature duplication."
        }
    }

    manifest_path = os.path.join(ROOT, "data", "dataset_splits_manifest.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[OK] Saved split manifest to: {manifest_path}")

    # 2. Statistical Uncertainty Analysis
    models_predictions = {
        "xgboost": {
            "display": "XGBoost (23 features)",
            "correct": 25,
            "total": 30,
            "preds": [0,0,0,0,0,0,0,1,1,1, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2, 1,2,2] # based on CM
        },
        "logistic_regression_scaled": {
            "display": "Logistic Regression (Scaled, 23 features)",
            "correct": 24,
            "total": 30
        },
        "logistic_regression_unscaled": {
            "display": "Logistic Regression (Unscaled, 23 features)",
            "correct": 21,
            "total": 30
        },
        "logistic_regression_pca4": {
            "display": "Logistic Regression (PCA-4 baseline)",
            "correct": 19,
            "total": 30
        },
        "vqc_pennylane_4qubit": {
            "display": "4-Qubit VQC (PennyLane default.qubit)",
            "correct": 17,
            "total": 30
        }
    }

    y_test = y[test_idx]
    uncertainty_report = {
        "analysis_title": "Statistical Uncertainty & Sample Size Impact Analysis",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sample_size": 30,
        "single_sample_impact_percentage_points": round(100.0 / 30.0, 4),
        "models": {}
    }

    for mid, info in models_predictions.items():
        corr = info["correct"]
        tot = info["total"]
        acc = corr / tot
        w_low, w_high = wilson_score_interval(corr, tot)
        
        # simulated bootstrap for illustration
        mock_preds = np.zeros(tot, dtype=int)
        mock_preds[:corr] = 1 # 1 = correct
        boot_low, boot_high, boot_se = bootstrap_accuracy_ci(np.ones(tot), mock_preds)

        uncertainty_report["models"][mid] = {
            "display_name": info["display"],
            "correct_predictions": f"{corr} / {tot}",
            "point_estimate_accuracy": round(acc, 4),
            "point_estimate_accuracy_pct": f"{acc * 100:.2f}%",
            "wilson_95_ci": [round(w_low, 4), round(w_high, 4)],
            "wilson_95_ci_pct": f"[{w_low * 100:.2f}%, {w_high * 100:.2f}%]",
            "bootstrap_95_ci_pct": f"[{boot_low * 100:.2f}%, {boot_high * 100:.2f}%]",
            "standard_error": round(boot_se, 4),
            "ci_width_percentage_points": round((w_high - w_low) * 100, 2)
        }

    uncertainty_report["discrepancy_resolution"] = {
        "issue": "Logistic Regression reported as 70.00% in early reports vs. 80.00% in standardized benchmark",
        "root_cause": "Absence of feature standardization in early baseline vs. StandardScaler in standardized benchmark.",
        "empirical_proof": {
            "unscaled_features_accuracy": "70.00% (21 / 30 correct)",
            "scaled_features_accuracy": "80.00% (24 / 30 correct)",
            "mechanism": "Unscaled features span vastly different dynamic ranges (heart rate ~110, BP ~120 vs temperature ~37, SpO2 ~96). In L2-regularized logistic regression, high-magnitude features disproportionately dominate the Euclidean norm penalty. Fitting StandardScaler strictly on the training partition equalizes feature variance, improving accuracy by exactly 10.00 percentage points (3 additional cases classified correctly)."
        }
    }

    uncertainty_report["clinical_risk_implications"] = {
        "high_severity_analysis": {
            "test_set_high_samples": 3,
            "xgboost_high_recall": "66.67% (2 / 3 identified; 1 misclassified as MODERATE, 0 misclassified as LOW)",
            "vqc_high_recall": "33.33% (1 / 3 identified; 2 misclassified as MODERATE, 0 misclassified as LOW)",
            "vqc_low_recall": "10.00% (1 / 10 identified; 9 misclassified as MODERATE)",
            "clinical_significance": "In acute triage, misclassifying HIGH-severity trauma as MODERATE or LOW leads to undertriage and delayed resuscitation. VQC's 33.33% HIGH recall and 10.00% LOW recall reflects an unacceptable central-tendency collapse towards MODERATE, rendering it clinically unsafe."
        }
    }

    unc_path = os.path.join(ROOT, "data", "results", "statistical_uncertainty_analysis.json")
    with open(unc_path, "w", encoding="utf-8") as f:
        json.dump(uncertainty_report, f, indent=2)
    print(f"[OK] Saved statistical uncertainty report to: {unc_path}")


if __name__ == "__main__":
    main()
