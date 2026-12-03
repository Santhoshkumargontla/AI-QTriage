# AI-QTriage Computational Efficiency & Latency Benchmark Report

**Execution Timestamp (UTC)**: `2026-11-02T08:38:59Z`  
**Hardware Platform**: `Windows-11-10.0.26300-SP0` (`Intel64 Family 6 Model 154 Stepping 3, GenuineIntel`)  
**Hardware Specifications**: 16 Logical CPU Cores (12 Physical) | 15.63 GB RAM (2.49 GB Available)  
**Execution Environment**: Python 3.14.5 | PyTorch 2.13.0+cpu (CPU, 12 threads) | GPU: None (CPU Execution)  

---

## 1. Latency & Throughput Summary

| Component / Stage | Mean (ms) | Median (ms) | P95 (ms) | Min (ms) | Max (ms) | Throughput (evals/sec) |
|---|---|---|---|---|---|---|
| **XGBoost Multimodal Prediction** | **2.96** | 2.9 | 3.44 | 2.69 | 3.5 | **337.63 cases/sec** |
| **XGBoost TreeExplainer (23 features)** | **44.77** | 43.99 | 56.97 | 32.52 | 58.82 | 22.34 cases/sec |
| **VQC 4-Qubit Quantum Simulation** | **7.64** | 7.26 | 10.09 | 6.11 | 10.45 | 130.93 circuits/sec |
| **ResNet34-U-Net Segmentation** | **130.93** | 130.6 | 138.7 | 124.63 | 139.78 | 7.64 fps |
| **EfficientNetV2 Classification** | **161.69** | 166.46 | 172.01 | 131.25 | 172.09 | 6.18 fps |
| **YOLO11 Lesion Detection (Direct)** | **67.34** | 67.4 | 73.06 | 53.83 | 86.17 | 14.85 fps |
| **YOLO11 Lesion Detection (SAHI Multi-Tile)** | **484.96** | 484.06 | 513.35 | 458.45 | 514.38 | 2.06 fps |
| **Complete End-to-End Pipeline** | **771.25** | **765.42** | **820.24** | 732.68 | 859.66 | **1.3 cases/sec** |

---

## 2. Memory & Resource Consumption Profile

- **Process Initial RSS**: `569.98 MB`
- **Process Peak RSS (Loaded ML Weights & Pipeline)**: `863.21 MB`
- **Runtime Memory Overhead**: `293.22 MB`
- **System Total RAM**: `15.63 GB`
- **System Available RAM**: `2.49 GB`

---

## 3. Scientific Findings & Discussion

1. **Computational Bottlenecks**:
   - The end-to-end multimodal pipeline completes in an average of **771.25 ms (~1.3 cases/sec)** on standard commodity laptop CPU hardware.
   - The primary computational cost is located in the multi-tile SAHI vision inference (**484.96 ms**), which tiles high-resolution skin photographs across multiple sliding windows to detect small lacerations and cuts.
2. **Classical Tabular Efficiency**:
   - The primary decision model, 23-feature XGBoost, evaluates in **2.96 ms** with **337.63 inferences/sec**, making real-time clinical triage latency negligible once features are extracted.
   - SHAP TreeExplainer attributions for all 23 features require **44.77 ms**, enabling instant explainability on CPU without pre-computation.
3. **Quantum Simulation (PennyLane) Overhead**:
   - The 4-qubit VQC executed via PennyLane `default.qubit` state-vector simulation takes **7.64 ms**, which is significantly slower than XGBoost (2.96 ms) despite operating on only 4 PCA-compressed features. This confirms that classical state-vector quantum simulation incurs computational overhead with zero speedup or advantage over classical tree ensembles in this regime.
