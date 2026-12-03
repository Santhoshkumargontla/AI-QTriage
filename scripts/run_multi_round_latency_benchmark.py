"""
Multi-Round Independent Latency Benchmark Suite
================================================
Conducts 10 independent rounds of high-precision latency measurements.
Each round conducts 5 warmup sweeps (150 calls) followed by 10 measurement sweeps
across all 30 held-out test cases (300 calls per round x 10 rounds = 3,000 predictions per model).

Measures:
  1. XGBoost (23 features)
  2. Logistic Regression (23 features, Scaled Pipeline)
  3. Logistic Regression (PCA-4 baseline)
  4. 4-Qubit VQC (Full End-to-End, PennyLane default.qubit)
  5. 4-Qubit VQC (Circuit-Only QNode forward pass)

Outputs per-round summary, cross-round variance, grand distribution percentiles,
standard error of the mean, and 95% confidence intervals.
"""

import os
import sys
import time
import json
import psutil
import platform
import numpy as np
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import torch
import pennylane as qml
import xgboost as xgb_pkg
import sklearn

from ml.classifiers.vqc_classifier import VQCClassifier
from ml.classifiers.xgboost_classifier import XGBoostClassifier
from ml.training.train_xgboost import generate_multimodal_dataset, get_leakage_free_splits
from ml.models.canonical_paths import VQC_DIR, XGB_CANONICAL


def main():
    print("=" * 80)
    print("STARTING 10-ROUND INDEPENDENT LATENCY & RUNTIME VARIABILITY BENCHMARK")
    print("=" * 80)

    # 1. Dataset
    X, y = generate_multimodal_dataset(num_samples=200, seed=42)
    train_idx, val_idx, test_idx = get_leakage_free_splits(X=X, num_samples=200, seed=42)
    X_train, y_train = X[train_idx], y[train_idx]
    X_test = X[test_idx]
    n_test = len(X_test)

    # 2. Models
    xgb = XGBoostClassifier(XGB_CANONICAL)
    
    lr_23d = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, random_state=42))
    ])
    lr_23d.fit(X_train, y_train)

    vqc = VQCClassifier(VQC_DIR)
    X_train_pca = np.clip(vqc.pca.transform(vqc.scaler.transform(X_train)), -3.0, 3.0)
    lr_pca4 = LogisticRegression(max_iter=1000, random_state=42)
    lr_pca4.fit(X_train_pca, y_train)

    X_test_pca = [np.clip(vqc.pca.transform(vqc.scaler.transform(vec.reshape(1, -1)))[0], -3.0, 3.0) for vec in X_test]

    # Predict callables
    models = {
        "xgboost": {
            "name": "XGBoost (Full 23-d path)",
            "fn": lambda vec: xgb.predict(vec),
            "type": "classical_ensemble"
        },
        "logistic_regression_23d": {
            "name": "Logistic Regression (23-d Scaled Pipeline)",
            "fn": lambda vec: lr_23d.predict_proba(vec.reshape(1, -1))[0],
            "type": "classical_linear"
        },
        "logistic_regression_pca4": {
            "name": "Logistic Regression (PCA-4 baseline)",
            "fn": lambda vec: lr_pca4.predict_proba(np.clip(vqc.pca.transform(vqc.scaler.transform(vec.reshape(1, -1))), -3.0, 3.0))[0],
            "type": "classical_pca_linear"
        },
        "vqc_end_to_end": {
            "name": "4-Qubit VQC (Full E2E path, default.qubit)",
            "fn": lambda vec: vqc.predict(vec),
            "type": "quantum_simulated_e2e"
        },
        "vqc_circuit_only": {
            "name": "4-Qubit VQC (Circuit-Only QNode forward)",
            "fn": lambda vec_pca: vqc._forward(vqc.q_weights, vqc.lin_weights, vqc.lin_bias, vec_pca),
            "type": "quantum_simulated_qnode_only",
            "uses_precomputed_pca": True
        }
    }

    ROUNDS = 10
    WARMUP_SWEEPS = 5
    MEASURE_SWEEPS_PER_ROUND = 10
    CALLS_PER_ROUND = MEASURE_SWEEPS_PER_ROUND * n_test # 300 calls
    TOTAL_CALLS = ROUNDS * CALLS_PER_ROUND # 3,000 calls per model

    results = {}

    for mid, mcfg in models.items():
        print(f"\nBenchmarking {mcfg['name']} across {ROUNDS} independent rounds...")
        round_summaries = []
        all_measurements = []
        uses_pca = mcfg.get("uses_precomputed_pca", False)
        eval_data = X_test_pca if uses_pca else X_test

        # Overall model warmup
        for _ in range(WARMUP_SWEEPS):
            for item in eval_data:
                mcfg["fn"](item)

        total_wall_sec = 0.0

        for r in range(ROUNDS):
            # Per-round warmup
            for _ in range(2):
                for item in eval_data:
                    mcfg["fn"](item)

            round_times = []
            r_t0 = time.perf_counter()
            for _ in range(MEASURE_SWEEPS_PER_ROUND):
                for item in eval_data:
                    t0 = time.perf_counter()
                    mcfg["fn"](item)
                    round_times.append((time.perf_counter() - t0) * 1000.0)
            r_dur = time.perf_counter() - r_t0
            total_wall_sec += r_dur

            r_arr = np.array(round_times)
            r_mean = float(np.mean(r_arr))
            r_median = float(np.median(r_arr))
            r_p95 = float(np.percentile(r_arr, 95))
            r_std = float(np.std(r_arr))

            all_measurements.extend(round_times)
            round_summaries.append({
                "round": r + 1,
                "inferences": len(round_times),
                "duration_seconds": round(r_dur, 4),
                "mean_ms": round(r_mean, 4),
                "median_ms": round(r_median, 4),
                "p95_ms": round(r_p95, 4),
                "std_ms": round(r_std, 4),
                "throughput_cases_per_sec": round(len(round_times) / r_dur, 2)
            })
            print(f"  Round {r+1:02d}: Mean {r_mean:.3f} ms | Median {r_median:.3f} ms | P95 {r_p95:.3f} ms")

        # Aggregate analysis across all 3,000 predictions
        all_arr = np.array(all_measurements)
        round_means = np.array([rs["mean_ms"] for rs in round_summaries])
        grand_mean = float(np.mean(all_arr))
        grand_median = float(np.median(all_arr))
        grand_p95 = float(np.percentile(all_arr, 95))
        grand_p99 = float(np.percentile(all_arr, 99))
        grand_min = float(np.min(all_arr))
        grand_max = float(np.max(all_arr))
        grand_std = float(np.std(all_arr))
        
        # Inter-round variation (std dev across round means)
        inter_round_std = float(np.std(round_means))
        sem = inter_round_std / np.sqrt(ROUNDS)
        ci95_low = round(grand_mean - 1.96 * sem, 4)
        ci95_high = round(grand_mean + 1.96 * sem, 4)

        results[mid] = {
            "model_name": mcfg["name"],
            "model_type": mcfg["type"],
            "total_independent_rounds": ROUNDS,
            "predictions_per_round": CALLS_PER_ROUND,
            "total_measured_inferences": TOTAL_CALLS,
            "total_wall_clock_seconds": round(total_wall_sec, 4),
            "grand_mean_ms": round(grand_mean, 4),
            "grand_median_ms": round(grand_median, 4),
            "grand_p95_ms": round(grand_p95, 4),
            "grand_p99_ms": round(grand_p99, 4),
            "grand_min_ms": round(grand_min, 4),
            "grand_max_ms": round(grand_max, 4),
            "intra_prediction_std_ms": round(grand_std, 4),
            "inter_round_std_ms": round(inter_round_std, 4),
            "standard_error_of_mean_ms": round(sem, 4),
            "ci_95_ms": [ci95_low, ci95_high],
            "ci_95_display": f"[{ci95_low:.3f} ms, {ci95_high:.3f} ms]",
            "mean_plus_minus_display": f"{grand_mean:.3f} +/- {inter_round_std:.3f} ms",
            "sustained_serial_throughput_cases_per_sec": round(TOTAL_CALLS / total_wall_sec, 2),
            "round_by_round_summaries": round_summaries
        }
        print(f"--> Aggregate: {results[mid]['mean_plus_minus_display']} | 95% CI: {results[mid]['ci_95_display']} | Throughput: {results[mid]['sustained_serial_throughput_cases_per_sec']} cases/s")

    # Comparative ratios derived from grand means
    xgb_mean = results["xgboost"]["grand_mean_ms"]
    vqc_mean = results["vqc_end_to_end"]["grand_mean_ms"]
    lr_mean = results["logistic_regression_23d"]["grand_mean_ms"]
    vqc_circuit_mean = results["vqc_circuit_only"]["grand_mean_ms"]

    final_report = {
        "benchmark_title": "AI-QTriage 10-Round Independent Latency & Runtime Variability Benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_environment": {
            "platform": platform.platform(),
            "cpu_logical_threads": psutil.cpu_count(logical=True),
            "cpu_physical_cores": psutil.cpu_count(logical=False),
            "cpu_freq_current_mhz": psutil.cpu_freq().current if psutil.cpu_freq() else None,
            "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "python_version": platform.python_version(),
            "pennylane_version": qml.__version__,
            "xgboost_version": xgb_pkg.__version__,
            "scikit_learn_version": sklearn.__version__,
            "torch_threads": torch.get_num_threads(),
            "simulator_backend": "PennyLane default.qubit (state-vector classical CPU simulation)"
        },
        "methodology": "10 independent rounds. Each round conducted 5 warmup sweeps and 10 measurement sweeps across the 30-case held-out test split (300 predictions/round x 10 rounds = 3,000 predictions per model). Monotonic timing via time.perf_counter().",
        "models": results,
        "comparative_analysis": {
            "vqc_to_xgboost_latency_ratio": round(vqc_mean / xgb_mean, 2),
            "vqc_to_lr23d_latency_ratio": round(vqc_mean / lr_mean, 2),
            "xgboost_to_vqc_throughput_ratio": round(results["xgboost"]["sustained_serial_throughput_cases_per_sec"] / results["vqc_end_to_end"]["sustained_serial_throughput_cases_per_sec"], 2),
            "circuit_to_e2e_vqc_fraction_pct": f"{round((vqc_circuit_mean / vqc_mean) * 100, 2)}%",
            "conclusions": f"Across 3,000 predictions per model over 10 independent rounds, classical XGBoost ({results['xgboost']['mean_plus_minus_display']}) strictly outperforms 4-qubit VQC CPU simulation ({results['vqc_end_to_end']['mean_plus_minus_display']}) by a factor of {round(vqc_mean / xgb_mean, 2)}x in latency, and full-dimensional Logistic Regression ({results['logistic_regression_23d']['mean_plus_minus_display']}) outperforms VQC by {round(vqc_mean / lr_mean, 2)}x. QNode circuit simulation accounts for {round((vqc_circuit_mean / vqc_mean) * 100, 2)}% of total VQC inference time."
        }
    }

    out_file = os.path.join(ROOT, "data", "results", "multi_round_latency_benchmark.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print(f"\n[OK] 10-Round Latency Benchmark completed and saved: {out_file}")


if __name__ == "__main__":
    main()
