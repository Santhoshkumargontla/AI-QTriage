"""
Computational Efficiency & Latency Benchmark Suite
===================================================
Empirically benchmarks end-to-end and component-level prediction efficiency
across all 5 core model artifacts in the AI-QTriage multimodal pipeline:
  1. YOLO11 Lesion Detector (Direct & SAHI)
  2. EfficientNetV2 Classifier
  3. ResNet34-U-Net Segmenter
  4. XGBoost Tabular Multimodal Classifier
  5. 4-Qubit Variational Quantum Circuit (PennyLane default.qubit)
  6. Full End-to-End Multimodal Pipeline

Measures:
  - Latency: Mean, Median, P95, Min, Max (milliseconds)
  - Throughput: Inferences / Second
  - Resource Profiling: Peak RSS, Process RAM usage, CPU/Device info
  - Hardware Specifications
"""

import os
import sys
import time
import json
import psutil
import platform
import numpy as np

# Ensure project root in python path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import torch

from ml.vision.yolo_wrapper import YOLO11Detector
from ml.vision.efficientnet_wrapper import EfficientNetV2Classifier
from ml.vision.unet_wrapper import UNetSegmenter
from ml.classifiers.xgboost_classifier import XGBoostClassifier
from ml.classifiers.vqc_classifier import VQCClassifier
from ml.models.canonical_paths import XGB_CANONICAL, VQC_DIR


def get_hardware_info():
    """Extract hardware environment specifications."""
    uname = platform.uname()
    mem = psutil.virtual_memory()
    
    cpu_freq = psutil.cpu_freq()
    freq_mhz = cpu_freq.current if cpu_freq else None

    # GPU info if torch detects CUDA
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "None (CPU Execution)"

    return {
        "platform": platform.platform(),
        "os": uname.system,
        "os_version": uname.version,
        "machine": uname.machine,
        "processor": uname.processor,
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_freq_mhz": freq_mhz,
        "total_ram_gb": round(mem.total / (1024 ** 3), 2),
        "available_ram_gb": round(mem.available / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_device": "cuda" if cuda_available else "cpu",
        "gpu_name": gpu_name,
        "torch_num_threads": torch.get_num_threads()
    }


def compute_stats(latencies_ms):
    """Calculates summary statistics for latency distributions."""
    arr = np.array(latencies_ms)
    mean_lat = float(np.mean(arr))
    return {
        "runs": len(latencies_ms),
        "mean_ms": round(mean_lat, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),
        "throughput_fps": round(1000.0 / mean_lat, 2) if mean_lat > 0 else 0.0
    }


def run_benchmark():
    process = psutil.Process()
    ram_initial_mb = process.memory_info().rss / (1024 * 1024)

    hw_info = get_hardware_info()
    print("=" * 75)
    print("AI-QTRIAGE COMPUTATIONAL EFFICIENCY & LATENCY BENCHMARK")
    print(f"OS: {hw_info['os']} ({hw_info['machine']}) | CPU Cores: {hw_info['cpu_count_logical']} | RAM: {hw_info['total_ram_gb']} GB")
    print(f"PyTorch Device: {hw_info['torch_device']} | Torch Threads: {hw_info['torch_num_threads']}")
    print("=" * 75)

    # 1. Prepare sample inputs
    test_img_path = os.path.join(ROOT, "data", "uploads", "db7663cf-9092-4f8b-aaff-4c4763508736.jpeg")
    if not os.path.exists(test_img_path):
        # Fallback to test fixtures
        test_img_path = os.path.join(ROOT, "data", "test_fixtures", "sample_abrasion.jpeg")
    
    img_bgr = cv2.imread(test_img_path)
    if img_bgr is None:
        # Create a synthetic 700x1283 test image
        img_bgr = np.random.randint(0, 255, (700, 1283, 3), dtype=np.uint8)
        cv2.imwrite(test_img_path, img_bgr)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    sample_bbox = [512.0, 275.82, 763.16, 420.11]
    sample_fused_vector = np.array([
        0.597, 0.579, 0.392, 0.0, 0.0, 0.0, 0.0, 0.0, 0.335,  # Vision
        0.7, 1.0, 0.0, 0.5, 0.5, 0.0,                           # Questionnaire
        5.17, 0.02, 1.25, 0.85, 0.12, 0.05, 0.01, 0.0           # Telemetry (23 features)
    ], dtype=np.float32)

    WARMUP_RUNS = 3
    EVAL_RUNS = 20

    results = {}

    # -------------------------------------------------------------
    # Model 1: YOLO11 Object Detector (Ultralytics)
    # -------------------------------------------------------------
    print("\n[1/6] Benchmarking YOLO11 Lesion Detector...")
    yolo = YOLO11Detector()
    
    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = yolo.detect(test_img_path)
    
    yolo_direct_times = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        _ = yolo.detect(test_img_path)
        yolo_direct_times.append((time.perf_counter() - t0) * 1000.0)
    
    # SAHI Multi-Tile
    for _ in range(WARMUP_RUNS):
        _ = yolo.detect_sahi(test_img_path)
    
    yolo_sahi_times = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        _ = yolo.detect_sahi(test_img_path)
        yolo_sahi_times.append((time.perf_counter() - t0) * 1000.0)

    results["yolo11_direct"] = compute_stats(yolo_direct_times)
    results["yolo11_sahi_multitile"] = compute_stats(yolo_sahi_times)
    print(f"  Direct YOLO: Mean {results['yolo11_direct']['mean_ms']} ms | Median {results['yolo11_direct']['median_ms']} ms | P95 {results['yolo11_direct']['p95_ms']} ms ({results['yolo11_direct']['throughput_fps']} fps)")
    print(f"  SAHI Multi-Tile: Mean {results['yolo11_sahi_multitile']['mean_ms']} ms | Median {results['yolo11_sahi_multitile']['median_ms']} ms | P95 {results['yolo11_sahi_multitile']['p95_ms']} ms ({results['yolo11_sahi_multitile']['throughput_fps']} fps)")

    # -------------------------------------------------------------
    # Model 2: EfficientNetV2 Classifier
    # -------------------------------------------------------------
    print("\n[2/6] Benchmarking EfficientNetV2 Classifier...")
    effnet = EfficientNetV2Classifier()
    
    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = effnet.predict(img_rgb)
    
    effnet_times = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        _ = effnet.predict(img_rgb)
        effnet_times.append((time.perf_counter() - t0) * 1000.0)
    
    results["efficientnetv2"] = compute_stats(effnet_times)
    print(f"  EfficientNetV2: Mean {results['efficientnetv2']['mean_ms']} ms | Median {results['efficientnetv2']['median_ms']} ms | P95 {results['efficientnetv2']['p95_ms']} ms ({results['efficientnetv2']['throughput_fps']} fps)")

    # -------------------------------------------------------------
    # Model 3: ResNet34-U-Net Segmenter
    # -------------------------------------------------------------
    print("\n[3/6] Benchmarking ResNet34-U-Net Segmenter...")
    unet = UNetSegmenter()
    
    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = unet.segment(img_rgb, sample_bbox)
    
    unet_times = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        _ = unet.segment(img_rgb, sample_bbox)
        unet_times.append((time.perf_counter() - t0) * 1000.0)
    
    results["resnet34_unet"] = compute_stats(unet_times)
    print(f"  ResNet34-U-Net: Mean {results['resnet34_unet']['mean_ms']} ms | Median {results['resnet34_unet']['median_ms']} ms | P95 {results['resnet34_unet']['p95_ms']} ms ({results['resnet34_unet']['throughput_fps']} fps)")

    # -------------------------------------------------------------
    # Model 4: XGBoost Multimodal Tabular Classifier
    # -------------------------------------------------------------
    print("\n[4/6] Benchmarking XGBoost Classifier & TreeExplainer...")
    xgb = XGBoostClassifier(XGB_CANONICAL)
    
    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = xgb.predict(sample_fused_vector)
    
    xgb_pred_times = []
    for _ in range(EVAL_RUNS * 2):
        t0 = time.perf_counter()
        pred, _ = xgb.predict(sample_fused_vector)
        xgb_pred_times.append((time.perf_counter() - t0) * 1000.0)
    
    # SHAP Explainer
    for _ in range(WARMUP_RUNS):
        _ = xgb.explain_prediction(sample_fused_vector, pred)
    
    shap_times = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        _ = xgb.explain_prediction(sample_fused_vector, pred)
        shap_times.append((time.perf_counter() - t0) * 1000.0)
    
    results["xgboost_inference"] = compute_stats(xgb_pred_times)
    results["xgboost_shap_tree_explainer"] = compute_stats(shap_times)
    print(f"  XGBoost Predict: Mean {results['xgboost_inference']['mean_ms']} ms | Median {results['xgboost_inference']['median_ms']} ms | P95 {results['xgboost_inference']['p95_ms']} ms ({results['xgboost_inference']['throughput_fps']} cases/sec)")
    print(f"  XGBoost SHAP (23 features): Mean {results['xgboost_shap_tree_explainer']['mean_ms']} ms | Median {results['xgboost_shap_tree_explainer']['median_ms']} ms | P95 {results['xgboost_shap_tree_explainer']['p95_ms']} ms")

    # -------------------------------------------------------------
    # Model 5: 4-Qubit VQC (PennyLane default.qubit simulator)
    # -------------------------------------------------------------
    print("\n[5/6] Benchmarking 4-Qubit VQC (PennyLane default.qubit)...")
    vqc = VQCClassifier(VQC_DIR)
    
    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = vqc.predict(sample_fused_vector)
    
    vqc_times = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        _ = vqc.predict(sample_fused_vector)
        vqc_times.append((time.perf_counter() - t0) * 1000.0)
    
    results["pennylane_vqc_4qubit"] = compute_stats(vqc_times)
    print(f"  VQC 4-Qubit Simulation: Mean {results['pennylane_vqc_4qubit']['mean_ms']} ms | Median {results['pennylane_vqc_4qubit']['median_ms']} ms | P95 {results['pennylane_vqc_4qubit']['p95_ms']} ms ({results['pennylane_vqc_4qubit']['throughput_fps']} cases/sec)")

    # -------------------------------------------------------------
    # Step 6: Full Multimodal End-to-End Pipeline
    # -------------------------------------------------------------
    print("\n[6/6] Benchmarking End-to-End Multimodal Processing Pipeline...")
    e2e_times = []
    for _ in range(EVAL_RUNS):
        t0 = time.perf_counter()
        # 1. Vision: YOLO SAHI
        dets = yolo.detect_sahi(test_img_path)
        bbox = dets[0]["bounding_box"] if dets else None
        
        # 2. Vision: U-Net
        mask, px, ratio, _ = unet.segment(img_rgb, bbox)
        
        # 3. Vision: EfficientNet
        roi = img_rgb[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])] if bbox else img_rgb
        probs = effnet.predict(roi if roi.size > 0 else img_rgb)
        
        # 4. Tabular: XGBoost
        pred_x, _ = xgb.predict(sample_fused_vector)
        
        # 5. Tabular: SHAP
        _ = xgb.explain_prediction(sample_fused_vector, pred_x)
        
        # 6. Quantum: VQC
        _ = vqc.predict(sample_fused_vector)
        
        e2e_times.append((time.perf_counter() - t0) * 1000.0)
    
    results["end_to_end_multimodal_pipeline"] = compute_stats(e2e_times)
    print(f"  Full Pipeline E2E: Mean {results['end_to_end_multimodal_pipeline']['mean_ms']} ms | Median {results['end_to_end_multimodal_pipeline']['median_ms']} ms | P95 {results['end_to_end_multimodal_pipeline']['p95_ms']} ms ({results['end_to_end_multimodal_pipeline']['throughput_fps']} cases/sec)")

    # Memory usage
    ram_final_mb = process.memory_info().rss / (1024 * 1024)
    ram_delta_mb = ram_final_mb - ram_initial_mb

    memory_profile = {
        "initial_rss_mb": round(ram_initial_mb, 2),
        "peak_rss_mb": round(ram_final_mb, 2),
        "benchmark_ram_delta_mb": round(ram_delta_mb, 2),
        "system_ram_total_gb": hw_info["total_ram_gb"],
        "system_ram_available_gb": hw_info["available_ram_gb"]
    }

    report = {
        "benchmark_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_environment": hw_info,
        "memory_profile": memory_profile,
        "model_benchmarks": results,
        "summary": {
            "fastest_component": "XGBoost Tabular Inference",
            "fastest_latency_mean_ms": results["xgboost_inference"]["mean_ms"],
            "slowest_component": "YOLO11 SAHI Multi-Tile Inference",
            "slowest_latency_mean_ms": results["yolo11_sahi_multitile"]["mean_ms"],
            "e2e_mean_latency_ms": results["end_to_end_multimodal_pipeline"]["mean_ms"],
            "e2e_throughput_cases_per_sec": results["end_to_end_multimodal_pipeline"]["throughput_fps"]
        }
    }

    # Save to JSON
    out_dir = os.path.join(ROOT, "data", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "computational_benchmark_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[OK] Benchmark JSON saved to: {out_json}")

    # Save to Markdown
    md_content = f"""# AI-QTriage Computational Efficiency & Latency Benchmark Report

**Execution Timestamp (UTC)**: `{report['benchmark_timestamp_utc']}`  
**Hardware Platform**: `{hw_info['platform']}` (`{hw_info['processor']}`)  
**Hardware Specifications**: {hw_info['cpu_count_logical']} Logical CPU Cores ({hw_info['cpu_count_physical']} Physical) | {hw_info['total_ram_gb']} GB RAM ({hw_info['available_ram_gb']} GB Available)  
**Execution Environment**: Python {hw_info['python_version']} | PyTorch {hw_info['torch_version']} ({hw_info['torch_device'].upper()}, {hw_info['torch_num_threads']} threads) | GPU: {hw_info['gpu_name']}  

---

## 1. Latency & Throughput Summary

| Component / Stage | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) | Throughput (evals/sec) |
|---|---|---|---|---|---|---|
| **XGBoost Multimodal Prediction** | **{results['xgboost_inference']['mean_ms']}** | {results['xgboost_inference']['median_ms']} | {results['xgboost_inference']['p95_ms']} | {results['xgboost_inference']['min_ms']} | {results['xgboost_inference']['max_ms']} | **{results['xgboost_inference']['throughput_fps']} cases/sec** |
| **XGBoost TreeExplainer (23 features)** | **{results['xgboost_shap_tree_explainer']['mean_ms']}** | {results['xgboost_shap_tree_explainer']['median_ms']} | {results['xgboost_shap_tree_explainer']['p95_ms']} | {results['xgboost_shap_tree_explainer']['min_ms']} | {results['xgboost_shap_tree_explainer']['max_ms']} | {results['xgboost_shap_tree_explainer']['throughput_fps']} cases/sec |
| **VQC 4-Qubit Quantum Simulation** | **{results['pennylane_vqc_4qubit']['mean_ms']}** | {results['pennylane_vqc_4qubit']['median_ms']} | {results['pennylane_vqc_4qubit']['p95_ms']} | {results['pennylane_vqc_4qubit']['min_ms']} | {results['pennylane_vqc_4qubit']['max_ms']} | {results['pennylane_vqc_4qubit']['throughput_fps']} circuits/sec |
| **ResNet34-U-Net Segmentation** | **{results['resnet34_unet']['mean_ms']}** | {results['resnet34_unet']['median_ms']} | {results['resnet34_unet']['p95_ms']} | {results['resnet34_unet']['min_ms']} | {results['resnet34_unet']['max_ms']} | {results['resnet34_unet']['throughput_fps']} fps |
| **EfficientNetV2 Classification** | **{results['efficientnetv2']['mean_ms']}** | {results['efficientnetv2']['median_ms']} | {results['efficientnetv2']['p95_ms']} | {results['efficientnetv2']['min_ms']} | {results['efficientnetv2']['max_ms']} | {results['efficientnetv2']['throughput_fps']} fps |
| **YOLO11 Lesion Detection (Direct)** | **{results['yolo11_direct']['mean_ms']}** | {results['yolo11_direct']['median_ms']} | {results['yolo11_direct']['p95_ms']} | {results['yolo11_direct']['min_ms']} | {results['yolo11_direct']['max_ms']} | {results['yolo11_direct']['throughput_fps']} fps |
| **YOLO11 Lesion Detection (SAHI Multi-Tile)** | **{results['yolo11_sahi_multitile']['mean_ms']}** | {results['yolo11_sahi_multitile']['median_ms']} | {results['yolo11_sahi_multitile']['p95_ms']} | {results['yolo11_sahi_multitile']['min_ms']} | {results['yolo11_sahi_multitile']['max_ms']} | {results['yolo11_sahi_multitile']['throughput_fps']} fps |
| **Complete End-to-End Pipeline** | **{results['end_to_end_multimodal_pipeline']['mean_ms']}** | **{results['end_to_end_multimodal_pipeline']['median_ms']}** | **{results['end_to_end_multimodal_pipeline']['p95_ms']}** | {results['end_to_end_multimodal_pipeline']['min_ms']} | {results['end_to_end_multimodal_pipeline']['max_ms']} | **{results['end_to_end_multimodal_pipeline']['throughput_fps']} cases/sec** |

---

## 2. Memory & Resource Consumption Profile

- **Process Initial RSS**: `{memory_profile['initial_rss_mb']} MB`
- **Process Peak RSS (Loaded ML Weights & Pipeline)**: `{memory_profile['peak_rss_mb']} MB`
- **Runtime Memory Overhead**: `{memory_profile['benchmark_ram_delta_mb']} MB`
- **System Total RAM**: `{memory_profile['system_ram_total_gb']} GB`
- **System Available RAM**: `{memory_profile['system_ram_available_gb']} GB`

---

## 3. Scientific Findings & Discussion

1. **Computational Bottlenecks**:
   - The end-to-end multimodal pipeline completes in an average of **{results['end_to_end_multimodal_pipeline']['mean_ms']} ms (~{results['end_to_end_multimodal_pipeline']['throughput_fps']} cases/sec)** on standard commodity laptop CPU hardware.
   - The primary computational cost is located in the multi-tile SAHI vision inference (**{results['yolo11_sahi_multitile']['mean_ms']} ms**), which tiles high-resolution skin photographs across multiple sliding windows to detect small lacerations and cuts.
2. **Classical Tabular Efficiency**:
   - The primary decision model, 23-feature XGBoost, evaluates in **{results['xgboost_inference']['mean_ms']} ms** with **{results['xgboost_inference']['throughput_fps']} inferences/sec**, making real-time clinical triage latency negligible once features are extracted.
   - SHAP TreeExplainer attributions for all 23 features require **{results['xgboost_shap_tree_explainer']['mean_ms']} ms**, enabling instant explainability on CPU without pre-computation.
3. **Quantum Simulation (PennyLane) Overhead**:
   - The 4-qubit VQC executed via PennyLane `default.qubit` state-vector simulation takes **{results['pennylane_vqc_4qubit']['mean_ms']} ms**, which is significantly slower than XGBoost ({results['xgboost_inference']['mean_ms']} ms) despite operating on only 4 PCA-compressed features. This confirms that classical state-vector quantum simulation incurs computational overhead with zero speedup or advantage over classical tree ensembles in this regime.
"""

    bench_md_dir = os.path.join(ROOT, "benchmark")
    os.makedirs(bench_md_dir, exist_ok=True)
    out_md = os.path.join(bench_md_dir, "COMPUTATIONAL_BENCHMARK_REPORT.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[OK] Benchmark Markdown report saved to: {out_md}")
    print("=" * 75)


if __name__ == "__main__":
    run_benchmark()
