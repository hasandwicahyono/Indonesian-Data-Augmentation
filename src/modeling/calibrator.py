"""
Data-Driven Adaptive Imbalance Calibrator (Menon et al., ICML 2020).
Automatically inspects training label distribution and dynamically calibrates:
- Minority class(es) detection (minority_classes)
- Menon et al. Logit Adjustment activation (use_logit_adjustment)
- Optimal training logit adjustment margin (logit_adj_tau)
- Test / validation prior-shift compensation (eval_logit_adj_tau)
- Gradient-starvation target oversampling multipliers (target_oversample)
- Adaptive label smoothing regularization (label_smoothing)
- Safeguarded class-weighting activation (use_class_weights)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional


class AutoImbalanceCalibrator:
    @staticmethod
    def calibrate(
        train_df: pd.DataFrame,
        label_list: List[str],
        val_df: Optional[pd.DataFrame] = None,
        test_df: Optional[pd.DataFrame] = None,
        batch_size: int = 64,
        default_eval_tau: float = 0.0,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        counts = {lbl: int(sum(train_df["label"] == lbl)) for lbl in label_list}
        total_samples = max(1, len(train_df))
        num_classes = len(label_list)
        priors = {lbl: counts[lbl] / total_samples for lbl in label_list}
        uniform_prior = 1.0 / num_classes

        max_count = max(counts.values()) if counts else 1
        min_count = min(counts.values()) if counts else 1
        imbalance_ratio = max_count / max(1, min_count)

        # 1. Automatic Minority Detection
        # Minority if prior < 0.80 * uniform or count < 0.75 * median count
        median_count = float(np.median(list(counts.values())))
        minority_classes = [
            lbl for lbl in label_list
            if priors[lbl] < (0.80 * uniform_prior) or counts[lbl] < (0.75 * median_count)
        ]

        # 2. Dynamic Logit Adjustment (tau)
        # Menon et al. ICML 2020: activate when imbalance ratio exceeds 2.0x
        use_logit_adj = imbalance_ratio > 2.0
        if use_logit_adj:
            logit_adj_tau = float(np.clip(0.45 * np.log10(max(1.0, imbalance_ratio)), 0.35, 1.0))
        else:
            logit_adj_tau = 0.0

        # 3. Test/Val Prior Shift Detection
        # Checks if test/validation set has an elevated minority class prior relative to training
        eval_logit_adj_tau = default_eval_tau
        probe_df = test_df if (test_df is not None and len(test_df) > 0) else val_df
        if probe_df is not None and use_logit_adj and len(probe_df) > 0:
            probe_total = max(1, len(probe_df))
            probe_counts = {lbl: int(sum(probe_df["label"] == lbl)) for lbl in label_list}
            probe_priors = {lbl: probe_counts[lbl] / probe_total for lbl in label_list}
            for m_lbl in minority_classes:
                if probe_priors.get(m_lbl, 0.0) > 1.25 * priors[m_lbl]:
                    eval_logit_adj_tau = round(0.5 * logit_adj_tau, 2)
                    break

        if default_eval_tau > 0 and eval_logit_adj_tau == 0.0:
            eval_logit_adj_tau = default_eval_tau

        # 4. Target Oversampling (Preventing Batch Gradient Starvation)
        target_oversample = {}
        max_count = max(counts.values()) if counts else 1

        for m_lbl in minority_classes:
            expected_per_batch = batch_size * priors[m_lbl]
            ratio_to_max = counts[m_lbl] / max(1, max_count)
            if expected_per_batch < 0.5 or (ratio_to_max < 0.05 and imbalance_ratio > 10.0):
                # Severe tail starvation: allocate 4x replication to guarantee >= 0.8 sample per batch
                multiplier = 4
            elif expected_per_batch < 1.5 or ratio_to_max < 0.25:
                multiplier = 2
            elif ratio_to_max < 0.65 and len(counts) >= 4:
                # Multi-class fine-grained emotion / intent minority tail
                multiplier = 2
            else:
                multiplier = 1

            if multiplier > 1:
                target_oversample[m_lbl] = multiplier

        if not target_oversample:
            target_oversample = None

        # 5. Adaptive Label Smoothing
        label_smoothing = float(np.clip(0.08 / np.sqrt(1.0 + 0.5 * np.log10(max(1.0, imbalance_ratio))), 0.03, 0.08))

        # 6. Safety Guard for Class Weights
        use_class_weights = imbalance_ratio <= 10.0 and len(minority_classes) > 0

        calibrated = {
            "imbalance_ratio": round(imbalance_ratio, 2),
            "minority_classes": minority_classes,
            "use_logit_adjustment": use_logit_adj,
            "logit_adj_tau": round(logit_adj_tau, 2),
            "eval_logit_adj_tau": eval_logit_adj_tau,
            "target_oversample": target_oversample,
            "label_smoothing": round(label_smoothing, 3),
            "use_class_weights": use_class_weights,
        }

        if verbose:
            print("\n  [AUTO-CALIBRATION] Dataset Imbalance Analysis:")
            print(f"    - Class Counts: {counts}")
            print(f"    - Imbalance Ratio: {calibrated['imbalance_ratio']}x")
            print(f"    - Minority Classes: {calibrated['minority_classes']}")
            print(f"    - Logit Adjustment: {calibrated['use_logit_adjustment']} (tau={calibrated['logit_adj_tau']}, eval_tau={calibrated['eval_logit_adj_tau']})")
            print(f"    - Target Oversample: {calibrated['target_oversample']}")
            print(f"    - Label Smoothing: {calibrated['label_smoothing']}")
            print(f"    - Class Weights: {calibrated['use_class_weights']}")

        return calibrated

    @staticmethod
    def calibrate_multitask(
        train_df: pd.DataFrame,
        aspect_cols: List[str],
        label_list: List[str],
        val_df: Optional[pd.DataFrame] = None,
        test_df: Optional[pd.DataFrame] = None,
        batch_size: int = 64,
        verbose: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Computes per-aspect AIC parameters (tau, priors, label smoothing, valid class mask)."""
        per_aspect: Dict[str, Dict[str, Any]] = {}
        total = max(1, len(train_df))
        for asp in aspect_cols:
            df_a = pd.DataFrame({"text": train_df["text"], "label": train_df[asp]})
            val_a = pd.DataFrame({"text": val_df["text"], "label": val_df[asp]}) if val_df is not None else None
            test_a = pd.DataFrame({"text": test_df["text"], "label": test_df[asp]}) if test_df is not None else None
            present_labels = [lbl for lbl in label_list if int(sum(df_a["label"] == lbl)) > 0]
            cfg = AutoImbalanceCalibrator.calibrate(
                df_a, present_labels, val_df=val_a, test_df=test_a, batch_size=batch_size, verbose=False
            )
            counts = np.array([int(sum(df_a["label"] == lbl)) for lbl in label_list], dtype=np.float64)
            priors = np.clip(counts / total, 1e-8, 1.0)
            valid_mask = [counts[i] > 0 for i in range(len(label_list))]
            cfg["priors"] = priors.tolist()
            cfg["valid_mask"] = valid_mask
            per_aspect[asp] = cfg
            if verbose:
                print(f"  [AIC-MultiTask:{asp:12s}] IR={cfg['imbalance_ratio']:6.2f}x | tau={cfg['logit_adj_tau']:.2f} | ls={cfg['label_smoothing']:.3f}")
        return per_aspect

