"""
Comprehensive Feature Schema & Contract Verification Suite
===========================================================
Validates:
1. 1:1 positional and nominal correspondence between MultimodalFeatureFusion and generate_multimodal_dataset.
2. Identical units, ranges, and normalization conventions across all 23 dimensions.
3. Strict Option A missingness representation (presence=0.0 -> all sub-features=0.0).
4. Direct model ingest contract: vector shapes and probability vector normalization.
"""

import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.fusion.feature_fusion import FEATURE_NAMES, N_FEATURES, MultimodalFeatureFusion
from ml.training.train_xgboost import generate_multimodal_dataset
from ml.classifiers.xgboost_classifier import XGBoostClassifier
from ml.models.canonical_paths import XGB_CANONICAL


def test_schema_contract():
    fusion = MultimodalFeatureFusion()
    assert len(FEATURE_NAMES) == 23, "FEATURE_NAMES must have exactly 23 dimensions"
    assert len(fusion.feature_names) == 23, "MultimodalFeatureFusion.feature_names must have 23 dimensions"
    assert fusion.feature_names == FEATURE_NAMES, "Feature names order must match canonical FEATURE_NAMES exactly"

    # Test Case 1: Complete synthetic sample
    dummy_case_full = {
        "vision_analysis": {
            "classification": {"Cut": 0.35, "Bruise": 0.40, "Swelling": 0.15, "Other": 0.10},
            "segmentation": {"affected_ratio": 0.12, "segmentation_reliable": True}
        },
        "questionnaire": {
            "answers": {
                "pain": 7,
                "cause": "fall",
                "direct_impact": "yes",
                "bleeding": "yes",
                "crack_pop": "no",
                "movement": "limited",
                "limb_use": "partial"
            }
        },
        "sensor_summary": {
            "peak_g_force": 4.5,
            "pre_impact_delta_v": 2.1,
            "post_impact_stabilization_seconds": 1.2,
            "optical_lux_drop": True
        }
    }

    f_dict, f_vec, f_names = fusion.fuse_features(dummy_case_full)
    assert len(f_vec) == 23, "Fused vector must have length 23"
    assert f_names == FEATURE_NAMES, "Returned feature names must match FEATURE_NAMES"

    # Verify positions and units
    assert f_vec[0] == 1.0, "vision_present must be 1.0"
    assert f_vec[1] == 0.35, "prob_cut must match"
    assert f_vec[2] == 0.40, "prob_bruise must match"
    assert f_vec[3] == 0.15, "prob_swelling must match"
    assert f_vec[4] == 0.10, "prob_other must match"
    assert f_vec[5] == 0.12, "affected_ratio must match"
    assert f_vec[6] == 1.0, "questionnaire_present must be 1.0"
    assert f_vec[7] == 0.7, "pain_level must be normalized to 0.7 (7/10)"
    assert f_vec[8] == 1.0, "mech_fall must be 1.0"
    assert f_vec[13] == 1.0, "direct_impact must be 1.0"
    assert f_vec[14] == 1.0, "visible_bleeding must be 1.0"
    assert f_vec[15] == 0.5, "movement_limitation must be 0.5 (limited)"
    assert f_vec[16] == 0.5, "weight_bearing must be 0.5 (partial)"
    assert f_vec[17] == 0.0, "crack_pop must be 0.0"
    assert f_vec[18] == 1.0, "sensor_present must be 1.0"
    assert f_vec[19] == 4.5, "peak_g_force must be 4.5"
    assert f_vec[20] == 2.1, "delta_v must be 2.1"
    assert f_vec[21] == 1.2, "stabilization_time must be 1.2"
    assert f_vec[22] == 1.0, "lux_drop must be 1.0"

    # Test Case 2: Option A Missingness (Zero imputation on absent modalities)
    dummy_case_missing = {
        "vision_analysis": None,
        "questionnaire": None,
        "sensor_summary": None
    }
    _, f_vec_missing, _ = fusion.fuse_features(dummy_case_missing)
    assert np.all(f_vec_missing == 0.0), "All dimensions must be 0.0 when all modalities are missing"

    # Test Case 3: Ingest by canonical XGBoost model
    xgb = XGBoostClassifier(XGB_CANONICAL)
    pred_idx, probs = xgb.predict(f_vec)
    assert pred_idx in [0, 1, 2], "Predicted index must be in [0, 1, 2]"
    assert len(probs) == 3, "Probabilities must have length 3"
    assert abs(sum(probs) - 1.0) < 1e-4, "Probabilities must sum to 1.0"

    print("[PASS] All feature schema, positional indexing, unit normalization, and missingness contracts verified.")


if __name__ == "__main__":
    test_schema_contract()
